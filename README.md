# ESP32 Vietnamese ASR server

Stream push-to-talk audio from an ESP32-S3 to a Python host on the same Wi-Fi network. Send `END` to receive a spoken Vietnamese reply and the predicted intent ID over the open WebSocket. The dashboard pairs the original, filtered, and reply audio with the Vietnamese transcript. Spoken reminders are saved in SQLite and pushed back to the device when they are due. The FastAPI process runs Qwen ASR, the team's Joint v3 intent and slot model, and Piper text to speech locally.

## Pipeline

| Step | Component | Runs on | Measured time |
| --- | --- | --- | --- |
| Clean audio | 9-sample median declick, then a zero-phase high-pass at `HIGHPASS_HZ` | CPU, NumPy | a few ms |
| Speech to text | [Qwen3-ASR 1.7B ViMD fine-tune](https://huggingface.co/duclvQ/qwen3-asr-1.7b-vimd-full) | CUDA, or CPU BF16 | 1.5–2.6 s on CPU BF16 |
| Intent | RoBERTa v4 (default), ONNX INT8; or Joint v3 (intent, sub-action and slots); or TF-IDF + logistic regression | CPU | about 16 ms, or under 1 ms for TF-IDF |
| Reminder | Rule-based date and time reader in `app/reminders.py`, SQLite store | CPU | under 1 ms |
| Focus command | Rule parser in `app/focus.py` | CPU | under 1 ms |
| Reply speech | [Piper](https://github.com/OHF-Voice/piper1-gpl) `vi_VN-vais1000-medium`, canned replies cached at startup | CPU | 0 s cached, about 0.1 s otherwise |

Times were measured on 2026-12-07 in WSL with no GPU, using 1.4–3 s spoken commands. From `END` to the last reply byte took 1.6–2.7 s, almost all of it ASR. The server holds one recording at a time in the model: other clients wait for the lock.

## Installation

Use Python 3.12 on the inference host. An NVIDIA CUDA GPU is preferable for interactive use. CPU inference uses FP32 and may take considerably longer. Run commands from the project root.

```sh
python -m venv .venv
source .venv/bin/activate
```

On NVIDIA hosts, check the installed driver with `nvidia-smi`. Select the PyTorch pip installation command for your OS and a CUDA runtime supported by that driver. Run it in the activated environment before installing the server. Install matching PyTorch-family wheels if your platform requires them. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

```sh
pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
cp .env.example .env
```

## Checkpoint and startup

The first startup resolves `duclvQ/qwen3-asr-1.7b-vimd-full` and downloads root Safetensors weights plus tokenizer and processor assets into the Hugging Face cache. The fine-tune contains BF16 weights. The server loads the whole checkpoint on one device with `Qwen3ASRModel.from_pretrained()`.

On every startup, the server asks the Hub for the newest commit of the ASR model. If there is a new commit, it downloads only the changed files. Otherwise it reuses the cache. The log shows `Using <repo> at commit <hash>`. If the Hub is unreachable or returns a server error, startup logs a warning and loads the cached copy. Authentication and missing-repository errors still stop startup. A model given as a local directory is never checked. Updates happen only at startup, so restart the server to pick up a new commit. [ViMD model card](https://huggingface.co/duclvQ/qwen3-asr-1.7b-vimd-full) · [Qwen backend](https://github.com/QwenLM/Qwen3-ASR)

To prefetch before deployment, run either command. The script prints the local snapshot path.

```sh
python scripts/download_model.py
python scripts/download_model.py --cache-dir /data/hf-cache
```

For a custom cache, set `HF_HUB_CACHE=/data/hf-cache` in the launch environment or set `MODEL_ID` to the printed snapshot path. For disconnected operation, set `HF_HUB_OFFLINE=1` before launch. This skips the update check. Preserve the entire cache, including blobs referenced by snapshot symlinks, when moving it between machines. Keep caches outside the source tree.

## Intent models

The server ships three intent models. Only one is in memory at a time, and the dashboard switches between them. All predict the same 7 intents: `check_focus_session`, `focus_session_control`, `greeting`, `open_question`, `out_of_scope`, `repeat_response`, and `schedule_reminder`. The intent ID sent to the ESP32 comes from the label name, in the order of the ESP32 `IntentId` enum, never from a model's own class index. A model with a different label order needs no firmware change.

| | RoBERTa v4 (`roberta_v4`, default) | TF-IDF + LR (`tfidf_lr`) |
| --- | --- | --- |
| Model | 12-layer RoBERTa classifier, 20,481-token byte-level BPE vocabulary | TF-IDF word 1–2-grams + logistic regression, C=2 |
| File | `model_int8.onnx`, dynamic INT8, 99 MiB | `intent_pipeline.joblib`, 0.55 MB |
| Runtime | `onnxruntime` + `tokenizers`, no PyTorch | `scikit-learn` 1.9.x |
| Speed on CPU | about 16 ms per sentence | under 1 ms |
| Threshold | None. Every prediction is used. | 0.40. Lower scores send `-1`. |
| Accuracy on the team's 256-row test split | 91.4% | 87.5% before the threshold |
| Pause and resume | `focus_session_control` | `out_of_scope` |
| Author | [@Hiepnguyen17](https://github.com/Hiepnguyen17), [TTNT_MINIMATE](https://github.com/Hiepnguyen17/TTNT_MINIMATE/tree/68a89c79660032454fff27b9f9bb01cbddeaf444/minimate_intent_v4) | Another team member, `models/minimate_synthetic_v1` |

Most RoBERTa v4 errors on that test split are label disagreements rather than mistakes. The split labels resume and cancel requests, and greetings that mention studying, as `out_of_scope`. RoBERTa v4 labels them `focus_session_control` and `greeting`. The earlier BamiBERT classifier scored 91.8% on the same split and made most of the same choices. RoBERTa v4 replaced it on 2026-12-07.

**Joint v3** (`joint_v3`) is the same RoBERTa family with three outputs from one pass: the intent, one of 16 sub-actions (`reminder_create`, `reminder_lookup`, `reminder_delete`, `focus_start`, `focus_pause` and others), and a BIO slot tag per word for `TASK`, `DATE`, `TIME`, `PERIOD`, `RELATIVE`, `DURATION` and `REPEAT`. Its author reports 97.0% intent accuracy, 97.3% sub-action accuracy and 0.90 slot micro-F1 on a 367-sentence test set. Its sub-action and `TASK` slot drive reminders directly. The other two models give only the intent, so for them the action and task come from rules (see Reminders). It loads from `INTENT_JOINT_DIR`, by default `models/hf_joint_v3`, which needs `joint_config.json`, `tokenizer.json` and `joint_model_int8.onnx`. A missing default file is downloaded from `minimate_joint_v3/models/hf_joint_v3` in [the same repo](https://github.com/Hiepnguyen17/TTNT_MINIMATE/tree/68a89c79660032454fff27b9f9bb01cbddeaf444/minimate_joint_v3) at commit `68a89c7` and checked against its pinned SHA-256, about 105 MB. Text is split into words with the regular expression from the model's own code before tokenizing, and each word takes the slot tag of its first sub-word token.

Startup loads RoBERTa v4 from `INTENT_MODEL_DIR`, by default `models/hf_intent_v4`, on CPU. The folder needs `config.json` with the intent names in `id2label`, `tokenizer.json`, and `model_int8.onnx`. When the folder is the default and a file is missing, startup downloads it from `minimate_intent_v4/models/hf_intent_v4` in [the `Hiepnguyen17/TTNT_MINIMATE` repo](https://github.com/Hiepnguyen17/TTNT_MINIMATE/tree/68a89c79660032454fff27b9f9bb01cbddeaf444/minimate_intent_v4) at commit `68a89c7` and checks its pinned SHA-256. The download is about 105 MB. Later starts use the local copy and work offline. The folder is ignored by git. To use a newer export, point `INTENT_MODEL_DIR` at it, or update the commit and hashes in `app/intent.py`. Inputs are cut at 64 tokens, as in training. Load takes about 2 s. Set `INTENT_DEFAULT_MODEL=joint_v3` or `tfidf_lr` to start with another model. An enabled classifier must load before the server is ready. Set `INTENT_ENABLED=false` for transcription-only operation.

The TF-IDF + logistic regression pipeline has a validated confidence threshold of 0.40. Place its `intent_pipeline.joblib` and `inference_config.json` in `INTENT_TFIDF_DIR`, which defaults to `models/minimate_synthetic_v1`, committed because the model is not published online. The server checks the SHA-256 in `inference_config.json` before loading, and loads the pickle through an allowlist that refuses any class except the 8 sklearn, numpy, and joblib classes the pipeline uses. It needs `scikit-learn` 1.9.x. A version mismatch logs one warning. `INTENT_DEFAULT_MODEL` picks the model loaded at startup.

`scripts/train_tfidf.py` retrains that pipeline on the latest [minimate_intent](https://huggingface.co/datasets/nguen2929/minimate_intent) dataset. It uses the same paraphrase-group split as the earlier BamiBERT training notebook and picks word (1, 2) or char_wb (3, 5) n-grams and C from 0.5 to 4 by validation macro-F1. It then picks the threshold with the fewest in-scope rejections among those with ≥95% accepted accuracy, ≤10% OOS false accepts and ≤15% false rejects. It writes `intent_pipeline.joblib`, `inference_config.json`, `comparison.json` and `test_split.csv` to `models/minimate_tfidf_<commit>`. The comparison scores the team pipeline as shipped and the team recipe retrained on its original 1796-row dataset without our validation and test texts. The shipped pipeline may have trained on every test text, so only the retrained recipe is a clean comparison. The script exits 1 when no threshold passes, and the server then refuses the pipeline. Point `INTENT_TFIDF_DIR` at the output folder to use it.

```sh
python scripts/train_tfidf.py
python scripts/train_tfidf.py --revision <commit> --output models/minimate_tfidf_test
python scripts/train_tfidf.py --input data.csv --baseline '' --baseline-revision ''
```

## Text to speech

Startup then loads the [Piper](https://github.com/OHF-Voice/piper1-gpl) voice `TTS_VOICE` on CPU, by default [`vi_VN-vais1000-medium`](https://huggingface.co/rhasspy/piper-voices/tree/main/vi/vi_VN/vais1000/medium) from `rhasspy/piper-voices`. The first start downloads its 61 MB ONNX model and config into the Hugging Face cache. Later starts use the cache when the Hub is unreachable or `HF_HUB_OFFLINE=1`. Startup synthesizes every canned reply once, about 2 s, so those replies cost nothing per request. Other Piper voices work by name, for example `vi_VN-25hours_single-low`, or as a local `.onnx` path with its `.onnx.json` beside it. A voice that fails to load stops startup. Set `TTS_ENABLED=false` to skip TTS and send the filtered recording back instead, as earlier versions did.

Before Piper reads a reply, `app/tts_text.py` writes out every number, time, date and symbol as Vietnamese words, so the voice says them the same way every time. The dashboard and logs keep the original text.

| Written | Spoken |
| --- | --- |
| `08:30`, `8h30` / `08:00`, `8h` | `tám giờ ba mươi` / `tám giờ` |
| `08:99` (not a clock time) | `tám hai chấm chín mươi chín` |
| `8,5`, `8.5` / `3.14` / `0,05` | `tám phẩy năm` / `ba phẩy mười bốn` / `không phẩy không năm` |
| `15/12` / `15/12/2026` | `ngày mười lăm tháng mười hai` / `… năm hai nghìn không trăm hai mươi sáu` |
| `1.000.000` / `50.000đ`, `50k` | `một triệu` / `năm mươi nghìn đồng` |
| `50%` / `-5` / `5-10 km` | `năm mươi phần trăm` / `âm năm` / `năm đến mười ki lô mét` |
| `thứ 4` | `thứ tư` |
| `21`, `24`, `105`, `1005` | `hai mươi mốt`, `hai mươi tư`, `một trăm linh năm`, `một nghìn không trăm linh năm` |
| `0912345678` | Digit by digit, like any number with a leading zero |
| `&`, `+`, `=` / `MiniMate` | `và`, `cộng`, `bằng` / `mi ni mết` |

A dot followed by exactly three digits separates thousands, as in Vietnamese; any other dot or comma between digits is a decimal point. Numbers of a trillion or more are read digit by digit. A hyphen between two numbers is read as a range, so an ISO date like `2026-12-08` would come out as one.

## Reminder database

Startup opens the SQLite file `DB_PATH`, by default `data/minimate.db`, and brings its schema up to date. A file that can't be opened, isn't SQLite, or was written by a newer server stops startup. The folder and file are ignored by git. The schema follows the reminder tables in [Hiepnguyen17/TTNT_MINIMATE](https://github.com/Hiepnguyen17/TTNT_MINIMATE/blob/68a89c79660032454fff27b9f9bb01cbddeaf444/minimate_joint_v3/src/minimate/reminder_storage.py), with real foreign keys.

| Table | Holds |
| --- | --- |
| `reminders` | `content`, `due_at`, optional `repeat_rule`, `timezone` (default `Asia/Ho_Chi_Minh`), `status` (`scheduled`, `done` or `cancelled`), and the `transcript` that created it |
| `reminder_deliveries` | One row per delivered occurrence, unique on reminder and time, with `pending`, `delivered` or `failed` and the error. Deleting a reminder deletes its deliveries. |

Times are stored as UTC ISO 8601, so text order is time order, and must be timezone-aware. `PRAGMA user_version` records the schema version. Each new version is a script appended to `MIGRATIONS` in `app/storage.py`.

## Reminders

Every intent model handles reminders. The model only has to label the request `schedule_reminder`; `app/reminders.py` does the rest:

- **Action** (create, list or delete): Joint v3's sub-action. RoBERTa v4 and TF-IDF give only the intent, so keywords decide: `xóa`/`hủy`/`bỏ` … `nhắc`/`lịch` deletes, `xem`/`liệt kê` … `lịch`, `có lịch … gì` lists, anything else creates. These are adapted from the fallback patterns in Hiep's `slot_normalizer.py`.
- **Task**: Joint v3's `TASK` slot. Without one, the rules take the transcript, remove the time words the parser below used, treat `nhắc tôi` as a break, trim filler such as `nhắc`, `giúp`, `nhé`, and keep the longest part: `Chín giờ tối mai tôi phải đi học, bạn nhớ nhắc tôi.` gives `đi học`.
- **Date and time**: always read from the transcript with fixed rules, in `TIMEZONE`, so a model mistake can't set a wrong alarm.

Joint v3 finds the task more reliably on unusual phrasings, because it learned where the task is.

The dialogue follows `task_manager.py` in Hiep's standalone build, one connection at a time:

| Said | Result |
| --- | --- |
| `Nhắc mình tám giờ tối mai học bài.` | Saves "học bài" at 20:00 tomorrow: `Được rồi, mình sẽ nhắc bạn học bài lúc tám giờ tối ngày mai.` |
| `Nhắc tôi học bài.` then `Tám giờ tối mai.` | Asks `Bạn muốn mình nhắc lúc mấy giờ?`, then saves. A missing task is asked the same way. A date or period said first carries over: `Tối mai nhắc tôi gọi mẹ.` then `Lúc chín giờ.` means 21:00 |
| The same task at the same time again | `Mình đã lưu lời nhắc … rồi.` and saves nothing |
| `Sáu giờ sáng mỗi ngày nhắc tôi tập thể dục.` | Saves a daily reminder |
| `Xem các lời nhắc của tôi.`, `Ngày mai tôi có lịch gì?`, `Nhắc lại lịch của tôi.` | Lists up to 3 scheduled reminders, filtered to the day when one is named |
| `Xóa lời nhắc học bài.` then `Đồng ý.` | Asks first, then cancels it. `Không` or `Thôi` keeps it |
| `Xóa lời nhắc.` with several saved | Reads up to 5 as a numbered list. Answer `số hai`, `số một và số ba` or `tất cả`, then confirm |
| Deleting a daily or weekly reminder | Asks `Bạn muốn bỏ lần tới hay hủy cả lịch?`. `Chỉ lần tới` skips the next occurrence; `cả lịch` cancels the series |
| `Đổi lời nhắc học bài sang chín giờ.` | `Mình chưa sửa được lời nhắc. Bạn xóa lời nhắc cũ rồi tạo lại nhé.` |

A half-finished reminder waits 2 minutes for its missing part. The next turn completes it only if it says a time (or, when the task is missing, says something task-like); other requests pass through, and `thôi` cancels it. A pending delete question is answered before the intent model, so `Đồng ý.` works even though the model calls it out of scope; anything that is not an answer drops the question. Explicit reminder wording counts whatever the model said: `nhắc tôi …`, `tạo lời nhắc`, `xóa lời nhắc`, `xem lịch`, `nhắc lại lịch`, and edits with `sửa`/`đổi`/`dời`. Focus words (`phiên`, `tập trung`, `bộ đếm`) without `lời nhắc` or `lịch` keep a focus command a focus command. Deletes can name the task, the day and the time (`Xóa lời nhắc lúc 8 giờ sáng`). Every reminder reply reaches the ESP32 as intent `6`.

Times can be spoken or written: `tám giờ`, `8 giờ 30`, `8 giờ rưỡi`, `mười giờ kém mười lăm`, `20h45`, with `sáng`, `trưa`, `chiều`, `tối` or `đêm`. Dates: `hôm nay`, `mai`, `ngày kia`, `thứ ba`, `chủ nhật`, `thứ ba tuần sau` (next week's Tuesday), `15/12`, `ngày hai mươi tháng mười hai`. Relative: `sau ba mươi phút`, `hai tiếng nữa`, `nửa tiếng nữa`. Repeats: `mỗi ngày`, `hằng tuần`. An hour without a period becomes the next matching time, for example `9 giờ` at 21:50 means 09:00 tomorrow. A past time, an hour outside the named period, two times in one sentence, an impossible date, a missing task or a missing time gets a spoken explanation and saves nothing. A negated request (`đừng nhắc…`) saves nothing.

A background task checks every second for due reminders. Each one goes to the first idle device on a connection that sent `CAP remind`, as a short two-tone chime followed by `Đến giờ rồi. Nhắc bạn: <task>.` A device that is recording or waiting for a reply is skipped. If it answers busy or doesn't answer within 30 s, the server tries again 15 s later. Each occurrence is delivered at most once, tracked in `reminder_deliveries`. A reminder that no device took within 10 minutes of its time is recorded as missed. Daily and weekly reminders then move to their next time; one-off reminders become `done`. The dashboard result for each recording includes the reminder reply under `reminder`.

## Running

```sh
python3 server.py
```

Run this command from the project root in your activated virtual environment. The server reads its bind settings from `.env` and starts one Uvicorn worker.

Before serving requests, startup loads the models and runs one warm-up using one second of silence for ASR and a short Vietnamese phrase for the enabled classifier. All models stay in memory between requests, including while the server is idle. A load or warm-up failure stops startup. Shutdown drains active model work before releasing the weights.

| Endpoint | Response |
| --- | --- |
| `GET /` | Service name, sample rate, WebSocket path |
| `GET /health` | Process health and configured model identity |
| `GET /ready` | HTTP 200 when the model can accept work, otherwise HTTP 503 when the endpoint is reachable |
| `GET /dashboard` | Local recording playback, transcripts, and ESP32 device log |
| `GET /simulate` | Local ESP32 simulator using the laptop microphone and speaker |
| `WS /ws/asr` | One or more push-to-talk recordings per connection |

Open [the recording dashboard](http://127.0.0.1:8000/dashboard) on the server laptop. Each recording shows the transcript and intent as they become available. Play or download the **Original** WAV to hear what arrived from the ESP32, the **Filtered** WAV to hear what ASR received, and the **Reply** WAV to hear what the ESP32 plays. The reply text appears under the intent. The dashboard keeps the last 10 valid recordings in memory and clears them on restart. Access is limited to localhost.

The **Intent model** dropdown at the top of the dashboard chooses which model classifies transcripts: **RoBERTa v4 (ONNX INT8)**, **Joint v3** or **TF-IDF + Logistic Regression**. Only the chosen model stays in memory. Switching unloads the current model first, then loads the new one in the background. The status shows a percentage and the current step, for example `Loading RoBERTa v4 (ONNX INT8)… 76% · Loading weights`. The dropdown is disabled until the load finishes, and the server refuses another switch with HTTP 409 until then. Transcripts that arrive during a load get no intent (`-1`). If a load fails, the error is shown, no model is loaded, and you can choose again. The choice lasts until restart, which loads `INTENT_DEFAULT_MODEL` again. Each recording shows which model produced its intent.

The **Device log** section shows the last 200 log lines the ESP32 sent over its WebSocket, with the receive time and the device IP. Each line starts with the device's uptime. Use it when the board runs on external power with no USB serial. The server also writes each line to its own log at INFO. Lines are kept in memory only and cleared on restart.

## ESP32 simulator

Open [the simulator](http://127.0.0.1:8000/simulate) on the server laptop to test without the board. The page acts as the ESP32-S3: the laptop microphone records, the laptop speaker plays the reply, and the page shows the 128×64 OLED as a pixel grid with the same face animations, plus the push button. It speaks the same `/ws/asr` protocol as the firmware, with no subprotocol, so recordings, replies and device log lines appear on the dashboard as usual, from `127.0.0.1`.

The page copies the firmware's behavior and limits. Press the button, or Space, to start recording, and press again to stop after at least 0.4 s. Recording stops by itself at 5 s and sends `END`. The listening face shows a progress bar on the bottom two rows. The reply is buffered up to 15 s and played after the intent arrives, at the speaker volume (60% by default, like `SPEAKER_VOLUME`). The reply face stays 3 s after playback. Pressing the button during a reply stops it. The page reconnects every 2 s, resets the connection after 120 s without a reply or after an early reply during recording, and sends each serial line as a `LOG` frame. It queues the last 24 lines while disconnected. The serial monitor accepts `r` and `s` like the firmware.

The browser asks for microphone access on the first recording and keeps the microphone open afterwards. Browsers only allow microphone access on `localhost` or HTTPS, so the simulator, like the dashboard, only answers local requests. Browser echo cancellation, noise suppression and automatic gain control are off by default, because the INMP441 has none. A checkbox turns them on for the next recording. The microphone is resampled to 16 kHz in an AudioWorklet that averages each window of input samples before decimating.

The OLED frames come from `app/oled_faces.json`, exported from the sketch's `face_frames_128x64.h`. After regenerating the faces in the client repo, export them again:

```sh
python scripts/export_oled_faces.py
python scripts/export_oled_faces.py path/to/face_frames_128x64.h
```

## Configuration

Process environment values override `.env`. Restart after changes.

| Setting | Default | Meaning |
| --- | --- | --- |
| `HOST`, `PORT` | `0.0.0.0`, `8000` | Server bind address and port |
| `MODEL_ID` | `duclvQ/qwen3-asr-1.7b-vimd-full` | Hub ID or local copy of its original root checkpoint |
| `MODEL_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, or `cuda:N` |
| `MODEL_DTYPE` | `auto` | CUDA uses native BF16 when supported, otherwise FP16. Explicit CUDA choices are `bf16` and `fp16`. CPU defaults to FP32 and can explicitly use `bf16`. |
| `INTENT_ENABLED` | `true` | Classify nonempty transcriptions. Set to `false` for transcription only. |
| `INTENT_MODEL_DIR` | `models/hf_intent_v4` | Folder holding the RoBERTa v4 `config.json`, `tokenizer.json`, and `model_int8.onnx`. The default folder is downloaded on first start. |
| `INTENT_DEFAULT_MODEL` | `roberta_v4` | Intent model loaded at startup: `roberta_v4`, `joint_v3` or `tfidf_lr` |
| `INTENT_JOINT_DIR` | `models/hf_joint_v3` | Folder holding the Joint v3 `joint_config.json`, `tokenizer.json` and `joint_model_int8.onnx`. The default folder is downloaded on first start. |
| `INTENT_TFIDF_DIR` | `models/minimate_synthetic_v1` | Folder holding the TF-IDF `intent_pipeline.joblib` and `inference_config.json` |
| `MAX_NEW_TOKENS` | `256` | Maximum generated tokens per utterance |
| `SAMPLE_RATE`, `ASR_LANGUAGE` | `16000`, `Vietnamese` | Fixed ESP32 protocol settings |
| `MIN_AUDIO_SECONDS`, `MAX_AUDIO_SECONDS` | `0.4`, `20` | Inclusive limits, checked in whole samples |
| `MAX_CONCURRENT_INFERENCES` | `1` | One active model call per process |
| `LOG_LEVEL` | `INFO` | Application log threshold |
| `HIGHPASS_HZ` | `100` | Remove audio below this frequency before ASR, from 0 to 300. `0` disables the filter |
| `TTS_ENABLED` | `true` | Speak a reply. `false` sends the filtered recording back instead |
| `TTS_VOICE` | `vi_VN-vais1000-medium` | Piper voice name from `rhasspy/piper-voices`, or a local `.onnx` file |
| `DB_PATH` | `data/minimate.db` | SQLite file for reminders. Its folder is created if missing. |
| `TIMEZONE` | `Asia/Ho_Chi_Minh` | IANA time zone for spoken times and reminder due times |

## ESP32 connection and protocol

For a serial-controlled ESP32-S3 and INMP441 client, see the [Arduino sketch and wiring guide](minimate-esp32s3-client/README.md).

Configure the ESP32-S3 and INMP441 capture path to produce **16 kHz, signed little-endian PCM16, mono**. If I2S capture uses wider slots, select the active microphone channel and convert its samples to PCM16 on the device. Connect to `ws://SERVER_IP:8000/ws/asr` using the inference host’s LAN IP. The receiver cannot infer a sample rate or channel count from raw PCM.

1. During recording, send raw PCM in binary WebSocket messages. Typical chunks are 1,600–3,200 bytes. One second occupies 32,000 bytes. Omit file headers.
2. On release, send the exact text message `END`. Wait for a reply before starting another recording.
3. Read the spoken reply as 16 kHz mono PCM16 in binary chunks of up to 1,600 bytes. Replies are at most 15 seconds (480,000 bytes) and can have no audio at all. With `TTS_ENABLED=false` the audio is the filtered recording, with the same byte count as the request. A final text message carries the intent ID and marks the end of the reply. Buffer the audio and play it after the intent arrives. For example, `2` means greeting. `-1` means the server could not provide an intent. Invalid recordings or failed transcription return only the error text response. [ESP32 client](minimate-esp32s3-client/README.md)

Each connection buffers its own recording. At `END`, the server applies a short median-based filter for sharp digital clicks. It then removes everything below `HIGHPASS_HZ`, reaching full level at 1.25 times that frequency. This takes out DC offset, rumble, and power-supply noise picked up by the microphone. The 300–4000 Hz speech band is unchanged. Both filters are zero-phase and keep the exact sample count. The server converts the filtered PCM to normalized NumPy Float32 for transcription. Broadband hiss and room noise are not removed. Inference runs in a worker thread under a shared lock. Audio stays in memory. Only outer whitespace and the exact leading `language Vietnamese<asr_text>` marker are trimmed from the transcript.

The same worker passes the cleaned transcript to the selected intent model. The reply's intent ID comes from the predicted label name, in the order of the ESP32 `IntentId` enum, so both models send the same ID for the same intent. If the TF-IDF model's confidence is below its threshold, the reply is `-1`, and the dashboard marks the prediction as below threshold. The dashboard shows the label, score, and model with the transcript and audio. It shows no intent when classification is disabled, the transcript is empty, or classification fails. Classifier errors are logged on the server.

The reply text depends on the intent. Each intent has one fixed Vietnamese phrase in `app/replies.py`, for example `Chào bạn, mình là MiniMate!` for greeting. `-1` gets `Xin lỗi, mình chưa nghe rõ. Bạn nói lại nhé.` `open_question` goes through `answer_question()`, a placeholder for a future LLM that always says `Để mình tìm nhé.` `repeat_response` replays the last reply on the same connection, or says there is nothing to repeat. Piper output is resampled to 16 kHz at 80% of full scale, and phrases outside the cache take about 0.1 s on CPU. If TTS fails, the server logs the error and sends the intent with no audio. With `asr-json`, the result's `reply` field holds `text`, `seconds` of audio, and `tts_seconds` spent synthesizing (0 when cached).

A device that plays pushed reminders sends `CAP remind` after connecting. When one is due and the connection is idle, the server sends the text `REMIND <id>`, the audio as binary chunks of up to 1,600 bytes, then `REMIND END`. The device answers `REMIND OK <id>` when it starts playing, or `REMIND BUSY <id>` when it can't, for example because a recording started. Reply frames and reminder frames never interleave on one connection. Devices that never send `CAP remind` get no reminder frames.

A device that draws named faces sends `CAP face`. Before each reply's audio, together with any `FOCUS` frame, the server then sends `FACE <name>`, one of `speaking`, `greeting`, `answer`, `unsupported`, `repeat`, `check_focus`, `focus_start`, `focus_cancel`, `reminder_set`, `reminder_list`, `success` or `unclear` (`app/faces.py`). It says what happened, not only the intent: a saved reminder is `reminder_set`, a list `reminder_list`, a delete `success`, a question back `unclear`. With `asr-json` the result's `face` field holds the same name.

An odd-length frame or overflowing recording receives `-1` immediately. Send the terminating `END` to clear the discarded recording before starting another, or reconnect to clear the connection's buffer. A text message that starts with `LOG ` carries one device log line. The server stores the first 500 characters for the dashboard and sends no reply. Log lines can arrive at any time, including during a recording, and leave the recording intact. Other unknown text messages are also ignored. Disconnecting discards the partial utterance.


## Focus timer

The `focus_session_control` and `check_focus_session` intents drive a countdown that runs on the ESP32 and shows on its screen. The server reads the command from the transcript (`app/focus.py`), speaks a reply with the real numbers, and tells the board what to do. The board owns the timer, so it keeps counting if the server restarts.

A board that supports the timer sends the text `CAP focus` after connecting. Before each `END` it sends `FOCUS <idle|running|paused> <seconds left>`. Boards that send neither get the old fixed replies and no timer commands, so older firmware keeps working.

| Said | Command | Spoken reply |
| --- | --- | --- |
| `bắt đầu hai mươi lăm phút`, `25 phút`, `một tiếng rưỡi`, `nửa tiếng` | `FOCUS start <seconds>` | `Được rồi, bắt đầu hai mươi lăm phút.` |
| `bắt đầu` with no time | `FOCUS start 300` | Five minutes is the default. |
| `tạm dừng` | `FOCUS pause` | `Đã tạm dừng.` |
| `tiếp tục` | `FOCUS resume` | `Tiếp tục nào.` |
| `dừng`, `hủy`, `kết thúc` | `FOCUS stop` | `Đã hủy phiên tập trung.` |
| `còn bao lâu` (check) | none | `Còn mười hai phút ba mươi giây nữa nhé.` |

The longest session is one hour (`MAX_FOCUS_SECONDS`, mirrored by the sketch). A longer time, an unreadable time, or a command with no session to act on gets a spoken explanation and no command. The command text frame arrives **before** the reply audio, because the firmware treats the first plain intent frame as the end of the reply. With `asr-json`, the result's `focus` field holds the command that was sent, or null. Pause and resume work only when the intent model labels them `focus_session_control`. Joint v3 and RoBERTa v4 do. The TF-IDF model treats them as out of scope.

## WAV client and benchmark

Use an uncompressed 16 kHz mono PCM16 WAV. The client extracts raw frames and sends them as fast as possible by default. The WAV client and benchmark request the `asr-json` WebSocket subprotocol for transcripts, scores, timings, and detailed errors.

```sh
python scripts/test_client.py sample.wav
python scripts/test_client.py sample.wav --reply-wav reply.wav
python scripts/test_client.py sample.wav --server ws://127.0.0.1:8000/ws/asr --chunk-ms 100 --realtime
python scripts/benchmark.py sample.wav
python scripts/benchmark.py clips/ --csv results.csv
```

The server reports ASR model time in seconds after acquiring the inference lock. CUDA measurements synchronize the selected device. The client shows the predicted intent and reply text when available. `--reply-wav` saves the returned audio, which is the filtered recording when `TTS_ENABLED=false`. `--filtered-wav` still works as an alias. The client measures elapsed time from sending `END` to receiving the reply. The benchmark measures request time from the first audio send through the reply, including intent classification, network transfer, and queueing. Connection setup and WAV decoding are outside that timer.

Real-time factor is model time divided by audio duration. Values below one indicate faster-than-real-time inference. GPU allocated and peak bytes are process allocator measurements on the selected device. Peak includes resident weights and temporary inference allocations. CPU results use JSON null for GPU metrics. Measure with representative recordings after the server is ready.

To evaluate accuracy, install the dev requirements. Supply a UTF-8 JSON object mapping each WAV path relative to the input directory to its reference transcript, e.g. `{"north/001.wav":"Xin chào"}`. For one file use its basename. The script reports corpus WER and CER separately from timing rows, using jiwer defaults with case and punctuation preserved.

```sh
python scripts/benchmark.py clips/ --references references.json --csv results.csv
```

## Verification

```sh
pip install -r requirements-dev.txt
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

Tests substitute the model during lifespan and exercise the real WebSocket handler. The TCP loopback test starts Uvicorn with the fake model and skips if the OS denies sockets. To verify actual hardware, start the server, check `/ready`, submit a known Vietnamese WAV, and inspect its transcript, device and timing.

## Operations and limitations

- **CUDA unavailable or unexpected CPU selection.** Check driver visibility and the PyTorch CUDA probe above. Set `MODEL_DEVICE=cuda:0` to require a GPU. An unsupported explicit device or precision fails startup.
- **Out of memory.** Allow VRAM for weights, model activations, token generation and the CUDA runtime. Check for duplicate workers and other GPU processes. Reduce the recording limit or token budget if inference exceeds available memory. Initialization failure aborts startup. A failed request logs its exception and returns an error on the same connection. The server keeps its configured device.
- **CPU memory error while loading Qwen.** Set `MODEL_DEVICE=cpu` and `MODEL_DTYPE=bf16` in `.env` to load the original BF16 weights and roughly halve Qwen's weight memory versus FP32. CPU BF16 speed and operator support depend on your processor and PyTorch build. Startup runs warm-up with the selected dtype.
- **Intent model download fails.** Startup stops if `models/hf_intent_v4` is incomplete and GitHub is unreachable, or if a downloaded file does not match its pinned SHA-256. Copy the three files from another machine or from `minimate_intent_v4/models/hf_intent_v4` in the `Hiepnguyen17/TTNT_MINIMATE` repo, or start with `INTENT_DEFAULT_MODEL=tfidf_lr`.
- **Offline load failure.** Confirm the cache directory and file permissions. Repeat the download online to populate missing shards, configuration and processor assets before enabling offline mode.
- **Distorted or unusually short text.** Check channel selection, endianness, I2S slot conversion, sample rate and token budget. The server transcribes complete utterances. It provides no interim text or voice activity detection. Its only noise reduction is the click filter and the low-frequency high-pass. Simultaneous clients share model capacity, so queues add latency.
- **ESP32 returns unrelated words.** Set `LOG_LEVEL=DEBUG` and look for `PCM levels` after speaking. A zero `signal_rms` means the captured samples were flat. Check that the INMP441 L/R wiring matches `MIC_SLOT`. A large `clipped` count points to a saturated or misdecoded signal. Compare with the same phrase sent through the WAV client to check whether the problem follows ESP32 capture.
- **LAN access and privacy.** Bind to a trusted LAN interface and restrict the port to intended devices. Anyone with network access can send recordings and consume GPU time. Plain WebSocket carries audio and transcripts without encryption. INFO logs include transcripts. Set `LOG_LEVEL=WARNING` to suppress normal transcript logs and restrict access to retained logs.

## Licensing

The server code uses the [MIT license](LICENSE). The fine-tune’s model card declares Apache-2.0. Its training dataset declares CC BY-NC-ND 4.0. Review the original terms and the model author’s commercial-use caveat for your deployment. Weights and dataset are distributed separately. [Model card](https://huggingface.co/duclvQ/qwen3-asr-1.7b-vimd-full) · [ViMD dataset card](https://huggingface.co/datasets/nguyendv02/ViMD_Dataset)

Text to speech uses `piper-tts`, which is GPL-3.0-or-later. Running the server yourself is unaffected. If you distribute the server together with `piper-tts`, the combined work falls under the GPL. Set `TTS_ENABLED=false` and leave `piper-tts` out of the install for an MIT-only deployment. The default `vi_VN-vais1000-medium` voice is trained on VAIS-1000, which is CC BY 4.0, so credit it where you ship the voice. `vi_VN-vivos-x_low` is CC BY-NC-SA 4.0, and the `25hours_single` dataset license is unknown. [Piper](https://github.com/OHF-Voice/piper1-gpl) · [Voice model card](https://huggingface.co/rhasspy/piper-voices/blob/main/vi/vi_VN/vais1000/medium/MODEL_CARD)

The Joint v3 and RoBERTa v4 intent models come from the `Hiepnguyen17/TTNT_MINIMATE` repo, which declares no license. Ask its author before redistributing the weights. The server downloads them at startup and does not include them.

## Credits

The RoBERTa v4 (`hf_intent_v4`, the default) and Joint v3 (`hf_joint_v3`) intent models were trained and exported to ONNX INT8 by GitHub user [@Hiepnguyen17](https://github.com/Hiepnguyen17). The reminder tables and the period rules for reading times follow `reminder_storage.py` and `day_periods.py` from the same repo. The repo [Hiepnguyen17/TTNT_MINIMATE](https://github.com/Hiepnguyen17/TTNT_MINIMATE) also holds a standalone MiniMate build with a Zipformer ASR, a joint intent and slot model (`minimate_joint_v3`), reminders, and a web monitor. This server uses the two intent models, from commit [`68a89c7`](https://github.com/Hiepnguyen17/TTNT_MINIMATE/tree/68a89c79660032454fff27b9f9bb01cbddeaf444/minimate_intent_v4). The team project is [Artificial-Intelligence_MiniMate](https://github.com/24022943/Artificial-Intelligence_MiniMate), which includes this server and the ESP32 client as submodules.
