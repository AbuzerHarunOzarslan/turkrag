import pytest

# A Turkish document full of traps: abbreviations, acronyms, ordinals, decimals,
# dates, quotes, ellipses and very long agglutinative words.
TURKISH_DOC = """\
T.C. Sağlık Bakanlığı'ndan Prof. Dr. Ayşe Yılmaz, 15.03.2024 tarihinde açıklama yaptı. \
Açıklamada hastanelerimizdeki yatak kapasitesinin %3,5 arttığı belirtildi. \
Doç. Dr. Mehmet Öz ise "Çekoslovakyalılaştıramadıklarımızdanmışsınızcasına bir hızla \
ilerliyoruz." dedi.

Bakanlık, Atatürk Cad. No. 12 adresindeki binada toplantı düzenledi. \
Toplantıya 1. Basamak sağlık kuruluşları, eğitim ve araştırma hastaneleri vb. katıldı. \
Katılımcılar; muvaffakiyetsizleştiricileştiriveremeyebileceklerimizden olan sorunları tartıştı.

II. Dünya Savaşı sonrasında kurulan sistemin 21. yüzyılda yenilenmesi gerektiği vurgulandı... \
Sonuçta herkes uzlaştı! Peki bütçe ne olacak? Bu soru, kitaplarımızdan ve \
araştırmalarımızdakilerden yola çıkılarak gelecek ay yanıtlanacak. \
Ayrıntılar için bkz. Ek 3."""


@pytest.fixture
def turkish_doc() -> str:
    return TURKISH_DOC
