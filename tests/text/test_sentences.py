import pytest

from turkrag.text import SentenceSplitter, split_sentences

CASES = [
    # plain
    ("Ali geldi. Ayşe gitti.", ["Ali geldi.", "Ayşe gitti."]),
    ("Geldin mi? Evet geldim! Harika.", ["Geldin mi?", "Evet geldim!", "Harika."]),
    # titles and institutional abbreviations
    (
        "T.C. Sağlık Bakanlığı'ndan Dr. Ayşe Yılmaz açıklama yaptı. Toplantı bitti.",
        ["T.C. Sağlık Bakanlığı'ndan Dr. Ayşe Yılmaz açıklama yaptı.", "Toplantı bitti."],
    ),
    ("Prof. Dr. Mehmet Bey ders verdi.", ["Prof. Dr. Mehmet Bey ders verdi."]),
    ("Doç. Dr. Can ve Av. Elif geldi.", ["Doç. Dr. Can ve Av. Elif geldi."]),
    ("Atatürk Cad. No. 5 adresinde.", ["Atatürk Cad. No. 5 adresinde."]),
    ("Bkz. Ek 3.", ["Bkz. Ek 3."]),
    ("Yön. Kurulu toplandı.", ["Yön. Kurulu toplandı."]),
    ("Gnl. Müdür geldi. Sonra gitti.", ["Gnl. Müdür geldi.", "Sonra gitti."]),
    ("Kom. Hazırlandı. Sonra geldi.", ["Kom. Hazırlandı.", "Sonra geldi."]),
    ("Üniv. öğrencileri geldi.", ["Üniv. öğrencileri geldi."]),
    ("Bşk.yrd. açıklama yaptı. Sonra ayrıldı.", ["Bşk.yrd. açıklama yaptı.", "Sonra ayrıldı."]),
    ("ABC Ltd. Şti. kuruldu. Sonra büyüdü.", ["ABC Ltd. Şti. kuruldu.", "Sonra büyüdü."]),
    # final abbreviations
    ("Elma, armut vb. meyveler aldık.", ["Elma, armut vb. meyveler aldık."]),
    ("Elma, armut vb. Sonra eve döndük.", ["Elma, armut vb.", "Sonra eve döndük."]),
    ("Kalem, defter vs. Hepsi masada.", ["Kalem, defter vs.", "Hepsi masada."]),
    # acronyms and initials
    ("T.B.M.M. Genel Kurulu toplandı.", ["T.B.M.M. Genel Kurulu toplandı."]),
    ("M.Ö. 3000 yılında yazı bulundu.", ["M.Ö. 3000 yılında yazı bulundu."]),
    ("M. Kemal Atatürk Samsun'a çıktı.", ["M. Kemal Atatürk Samsun'a çıktı."]),
    # numbers, ordinals, dates
    ("1. Dünya Savaşı 1914'te başladı.", ["1. Dünya Savaşı 1914'te başladı."]),
    (
        "III. Selim ıslahat yaptı. II. Mahmut devam etti.",
        ["III. Selim ıslahat yaptı.", "II. Mahmut devam etti."],
    ),
    ("15. yüzyılda İstanbul fethedildi.", ["15. yüzyılda İstanbul fethedildi."]),
    ("Nüfus 3.5 milyon oldu. Artış sürdü.", ["Nüfus 3.5 milyon oldu.", "Artış sürdü."]),
    ("Tarih 15.07.2016 idi. Gece uzundu.", ["Tarih 15.07.2016 idi.", "Gece uzundu."]),
    ("Ankara'ya gitti. 2020'de döndü.", ["Ankara'ya gitti.", "2020'de döndü."]),
    ("Saat 10.30'da başladı.", ["Saat 10.30'da başladı."]),
    # lowercase continuation (no split)
    ("Ne dedin? diye sordu.", ["Ne dedin? diye sordu."]),
    ("Bu bir örn. cümledir.", ["Bu bir örn. cümledir."]),
    # quotes and brackets
    ('"Geliyorum." dedi.', ['"Geliyorum." dedi.']),
    ('Ali "Geldim." dedi. Sonra oturdu.', ['Ali "Geldim." dedi.', "Sonra oturdu."]),
    ("Kitap bitti. (Ek bilgi aşağıda.) Son.", ["Kitap bitti.", "(Ek bilgi aşağıda.)", "Son."]),
    ('Sordu: "Kim?" Cevap yoktu.', ['Sordu: "Kim?"', "Cevap yoktu."]),
    # ellipsis
    ("Bekledi... Kimse gelmedi.", ["Bekledi...", "Kimse gelmedi."]),
    ("Bekledi… Kimse gelmedi.", ["Bekledi…", "Kimse gelmedi."]),
    ("Bekledi... ama gelmedi.", ["Bekledi... ama gelmedi."]),
    # urls stay intact
    (
        "Adres www.ornek.com.tr sitesinde. Yaz bize.",
        ["Adres www.ornek.com.tr sitesinde.", "Yaz bize."],
    ),
    # paragraphs
    ("Başlık\n\nİlk paragraf burada", ["Başlık", "İlk paragraf burada"]),
    ("Tek satır\ndevam ediyor.", ["Tek satır\ndevam ediyor."]),
    # Turkish capitals at sentence start
    (
        "Bitti. İkinci cümle. Işık yandı. Çok güzel. Şimdi. Ödev. Üzüm. Ğ yok.",
        [
            "Bitti.",
            "İkinci cümle.",
            "Işık yandı.",
            "Çok güzel.",
            "Şimdi.",
            "Ödev.",
            "Üzüm.",
            "Ğ yok.",
        ],
    ),
    # edge cases
    ("", []),
    ("   ", []),
    ("Noktasız cümle", ["Noktasız cümle"]),
]


@pytest.mark.parametrize(("text", "expected"), CASES)
def test_split_sentences(text: str, expected: list[str]) -> None:
    assert split_sentences(text) == expected


def test_spans_point_into_original_text() -> None:
    text = "  Dr. Ali geldi.   Sonra gitti.  "
    spans = list(SentenceSplitter().spans(text))
    assert [text[s:e] for s, e in spans] == ["Dr. Ali geldi.", "Sonra gitti."]


def test_split_on_newline() -> None:
    splitter = SentenceSplitter(split_on_newline=True)
    assert splitter.split("Başlık\nMetin burada.\n- madde") == [
        "Başlık",
        "Metin burada.",
        "- madde",
    ]


def test_extra_abbreviations() -> None:
    text = "Yön. Kurulu toplandı."
    assert split_sentences(text) == [text]  # yön is now in the shipped list
    extra_text = "Tes. Ekip kuruldu."
    assert split_sentences(extra_text) == ["Tes.", "Ekip kuruldu."]
    assert SentenceSplitter(extra_abbreviations=["tes"]).split(extra_text) == [extra_text]


def test_split_glued_is_opt_in_and_preserves_numbers_and_urls() -> None:
    glued = "geldi.Sonra gitti."
    assert split_sentences(glued) == [glued]
    splitter = SentenceSplitter(split_glued=True)
    assert splitter.split(glued) == ["geldi.", "Sonra gitti."]
    assert splitter.split("site.com adresi.") == ["site.com adresi."]
    assert splitter.split("Fiyat 3.5 TL.") == ["Fiyat 3.5 TL."]
    assert splitter.split("Tarih 15.07.2016 idi.") == ["Tarih 15.07.2016 idi."]
    assert splitter.split("Nüfus 100.000 kişi.") == ["Nüfus 100.000 kişi."]
    assert splitter.split("Fiyat 123.5 TL.") == ["Fiyat 123.5 TL."]
    assert splitter.split("Nüfus 1.250.000 kişi.") == ["Nüfus 1.250.000 kişi."]
    assert splitter.split("http://site.com adresi.") == ["http://site.com adresi."]


def test_split_glued_normal_boundary_is_not_duplicated() -> None:
    splitter = SentenceSplitter(split_glued=True)
    assert splitter.split("geldi. Sonra gitti.") == ["geldi.", "Sonra gitti."]


def test_default_split_after_dotted_number_is_unchanged() -> None:
    assert split_sentences("Sürüm 1.2. Sonra geldi.") == ["Sürüm 1.2.", "Sonra geldi."]
