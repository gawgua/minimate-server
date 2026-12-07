import pytest

from app.tts_text import number_words, spoken


@pytest.mark.parametrize(
    ("n", "words"),
    [
        (0, "không"),
        (5, "năm"),
        (10, "mười"),
        (14, "mười bốn"),
        (15, "mười lăm"),
        (21, "hai mươi mốt"),
        (24, "hai mươi tư"),
        (25, "hai mươi lăm"),
        (100, "một trăm"),
        (105, "một trăm linh năm"),
        (110, "một trăm mười"),
        (1005, "một nghìn không trăm linh năm"),
        (2026, "hai nghìn không trăm hai mươi sáu"),
        (1_000_000, "một triệu"),
        (1_000_005, "một triệu không trăm linh năm"),
        (2_500_000_000, "hai tỷ năm trăm triệu"),
        (-5, "âm năm"),
    ],
)
def test_number_words(n, words):
    assert number_words(n) == words


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("Họp lúc 08:30 nhé.", "Họp lúc tám giờ ba mươi nhé."),
        ("Họp lúc 8h30.", "Họp lúc tám giờ ba mươi."),
        ("Họp lúc 8h.", "Họp lúc tám giờ."),
        ("08:00", "tám giờ"),
        ("08:99", "tám hai chấm chín mươi chín"),
        ("Nhiệt độ 8,5 độ.", "Nhiệt độ tám phẩy năm độ."),
        ("Pi là 3.14.", "Pi là ba phẩy mười bốn."),
        ("Tỷ lệ 0,05.", "Tỷ lệ không phẩy không năm."),
        ("Giảm 50%.", "Giảm năm mươi phần trăm."),
        ("Giá 50.000đ hoặc 50k.", "Giá năm mươi nghìn đồng hoặc năm mươi nghìn đồng."),
        ("Dân số 1.000.000 người.", "Dân số một triệu người."),
        ("Hạn 15/12.", "Hạn ngày mười lăm tháng mười hai."),
        (
            "Nộp ngày 15/12/2026.",
            "Nộp ngày mười lăm tháng mười hai năm hai nghìn không trăm hai mươi sáu.",
        ),
        ("Học thứ 4 và thứ 7.", "Học thứ tư và thứ bảy."),
        ("Gọi 0912345678.", "Gọi không chín một hai ba bốn năm sáu bảy tám."),
        ("Chạy 5-10 km.", "Chạy năm đến mười ki lô mét."),
        ("Ngoài trời -5 độ.", "Ngoài trời âm năm độ."),
        ("Mình là MiniMate!", "Mình là mi ni mết!"),
        ("2 + 2 = 4", "hai cộng hai bằng bốn"),
        ("Được rồi, mình sẽ nhắc bạn học bài.", "Được rồi, mình sẽ nhắc bạn học bài."),
    ],
)
def test_spoken(text, said):
    assert spoken(text) == said


def test_tts_reads_the_spoken_form():
    from app.tts import TTSService
    from tests.conftest import FakeVoice

    tts = TTSService(FakeVoice())
    assert tts.synthesize("Lúc 8h") == tts.synthesize("Lúc tám giờ")
