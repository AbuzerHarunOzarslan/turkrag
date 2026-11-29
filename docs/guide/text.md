# Metin işleme

!!! abstract "English"
    This page explains Turkish-specific text processing: case conversion, normalization, tokenization, sentence splitting, and abbreviation handling.

Türkçe metin işlemede standart Python fonksiyonları (`.lower()`, `.upper()`) yanlış sonuç verir çünkü Türkçe harf kümesinde **İ/i** ve **I/ı** ayrı harflerdir. TürkRAG, bu sorunu çözmek için `lower_tr`, `upper_tr`, `normalize`, `tokenize`, `split_sentences` ve `SentenceSplitter` gibi yardımcı fonksiyonlar sağlar.

## Büyük/küçük harf dönüşümü

Python'ın yerel `lower()` metodu `"I"` harfini `"i"` yapar (Türkçede `"ı"` olmalı) ve `"İ"` harfini iki kod noktasına böler. TürkRAG bu sorunu `lower_tr` ve `upper_tr` ile çözer.

```python
from turkrag.text import lower_tr, upper_tr

# Türkçe doğru küçük harfe çevirme
print(lower_tr("IŞIK İSTANBUL"))  # 'ışık istanbul'

# Türkçe doğru büyük harfe çevirme
print(upper_tr("ışık istanbul"))  # 'IŞIK İSTANBUL'

# Python'ın yanlış davranışı (sadece karşılaştırma için)
print("I".lower())  # 'i'  (Türkçede yanlış)
print("İ".lower())  # 'i\u0307' (iki kod noktası)
```

## Metin normalizasyonu

`normalize` fonksiyonu metni temizlerken insan okunabilirliğini korur. Parametreler:

- `lowercase`: Tüm metni küçültür (varsayılan `False`).
- `strip_circumflex`: Şapkalı sesli harfleri (â, î, û) normal halleriyle değiştirir (varsayılan `False`).
- `unify_quotes`: Tipografik tırnak ve kesme işaretlerini (’ “ ” « » …) düz `'` ve `"` karakterlerine çevirir (varsayılan `True`).
- `collapse_whitespace`: Ardışık boşlukları tek boşluğa indirger, satırları kırpar ve paragraflar arasında en fazla bir boş satır bırakır (varsayılan `True`).

Ayrıca her zaman Unicode NFC birleştirmesi yapılır ve görünmez karakterler (yumuşak tire, sıfır genişlikli boşluk, BOM) silinir. Varsayılan ayarlarla şapkalar **korunur**; metin kullanıcıya ya da LLM'e gösterilebilir.

```python
from turkrag.text import normalize

metin = "Hâlâ  “kâr”  ediyor."
print(normalize(metin, strip_circumflex=True))  # 'Hala "kar" ediyor.'
```

## Arama anahtarı (`search_key`)

`search_key` fonksiyonu, metni agresif bir şekilde normalize ederek sözlük tabanlı aramalarda (BM25 vb.) daha iyi eşleşme sağlar. Türkçe kurallarıyla küçük harfe çevirir, şapkaları kaldırır, tırnakları birleştirir ve satır sonları dahil tüm boşlukları tek boşluğa indirir. Noktalama işaretlerine dokunmaz; kelimelere ayırmak için `tokenize` kullanın.

```python
from turkrag.text import search_key

print(search_key("  KÂR\nİSTANBUL’da "))
# "kar istanbul'da"
```

## Şapka kaldırma (`strip_circumflex`)

Sadece şapkalı sesli harfleri düzeltmek için bağımsız bir fonksiyon da mevcuttur.

```python
from turkrag.text import strip_circumflex

print(strip_circumflex("kâr"))  # 'kar'
```

## Tokenizasyon (`tokenize`)

`tokenize` metni kelime tokenlarına böler. Parametreler:

- `lowercase`: Tokenları küçültür (varsayılan `True`).
- `strip_circumflex`: Şapkalı sesli harfleri düzeltir (varsayılan `True`).
- `keep_apostrophe_suffix`: Kesme işaretinden sonraki eki token'da tutar (varsayılan `False`; `Türkiye'nin` → `türkiye`). Türkçede kesme işareti özel adı çekim ekinden ayırdığı için ekin atılması, `Türkiye'nin` ile `Türkiye'de` kelimelerini aynı token'a indirir.

```python
from turkrag.text import tokenize

# Apostroftan sonraki ekler atılır (varsayılan)
print(tokenize("Türkiye'nin en uzun nehri Kızılırmak'tır."))
# ['türkiye', 'en', 'uzun', 'nehri', 'kızılırmak']

# Ekleri korumak için
print(tokenize("Türkiye'nin en uzun nehri Kızılırmak'tır.", keep_apostrophe_suffix=True))
# ["türkiye'nin", 'en', 'uzun', 'nehri', "kızılırmak'tır"]
```

## Cümle bölme (`split_sentences` ve `SentenceSplitter`)

Türkçede kısaltmalar (Dr., Prof., vb.) cümle sonu algılanmamalıdır. `split_sentences` fonksiyonu varsayılan kısaltma sözlüğü ile çalışır. Daha fazla kontrol için `SentenceSplitter` sınıfını kullanın.

### Basit kullanım

```python
from turkrag.text import split_sentences

metin = "Prof. Dr. Ali Bey 1. Dünya Savaşı'nı anlattı. Çok ilginçti!"
print(split_sentences(metin))
# ["Prof. Dr. Ali Bey 1. Dünya Savaşı'nı anlattı.", 'Çok ilginçti!']
```

### `SentenceSplitter` ile gelişmiş kullanım

`SentenceSplitter` parametreleri:

- `abbreviations`: Özel bir `Abbreviations` nesnesi (yoksa varsayılan yüklenir).
- `extra_abbreviations`: Varsayılan listeye ek kısaltmalar eklemek için iterable.
- `split_on_newline`: Satır sonlarını da cümle sınırı say (varsayılan `False`).

```python
from turkrag.text import SentenceSplitter, load_abbreviations

# Varsayılan kısaltmaları yükle
abbr = load_abbreviations()
print("Varsayılan nonfinal kısaltma sayısı:", len(abbr.nonfinal))
print("Varsayılan final kısaltma sayısı:", len(abbr.final))

# Ek kısaltma ile splitter oluştur
splitter = SentenceSplitter(extra_abbreviations=["yön"], split_on_newline=True)

metin = "Gündem\nYön. Kurulu toplandı."
print(splitter.split(metin))
# ['Gündem', 'Yön. Kurulu toplandı.']

# split_on_newline=False (varsayılan): noktalamasız başlık sonraki cümleyle birleşir
splitter2 = SentenceSplitter(extra_abbreviations=["yön"])
print(splitter2.split(metin))
# ['Gündem\nYön. Kurulu toplandı.']

# Cümle başlangıç/bitiş offset'leri (spans)
for start, end in splitter.spans(metin):
    print(f"[{start}:{end}] -> {metin[start:end]!r}")
```

### Kısaltma sözlüğü yapısı

Kısaltmalar iki kümeye ayrılır:

- **nonfinal**: Arkasından gelen nokta cümleyi **asla** bitirmez (örn. `Dr.`, `Prof.`, `Cad.`).
- **final**: Cümle sonunda da gelebilir (örn. `vb.`, `vs.`); nokta, yalnızca sonraki kelime büyük harf ya da rakamla başlıyorsa cümleyi bitirir.

`T.C.`, `T.B.M.M.`, `M.Ö.` gibi harf-nokta kısaltmaları, `M. Kemal` gibi baş harfler ve `1. Dünya Savaşı`, `III. Selim` gibi sıra sayıları sözlüğe gerek kalmadan otomatik tanınır. Boş satır her zaman cümle sınırıdır.

Varsayılan sözlük `src/turkrag/text/data/abbreviations.txt` dosyasından yüklenir. Biçim: satır başına bir kısaltma, küçük harf, **sondaki nokta olmadan** (iç noktalar korunur: `t.c`, `a.ş`); `#` ile başlayan satırlar yorumdur:

```
[nonfinal]
dr
prof
cad
...

[final]
vb
vs
a.ş
...
```

### Kendi kısaltmanızı eklemek

Yeni bir kısaltma eklemek için iki yol vardır:

1. **Dosyayı düzenleyin**: `src/turkrag/text/data/abbreviations.txt` dosyasını açın, ilgili bölüme (`[nonfinal]` veya `[final]`) yeni bir satır ekleyin ve `tests/text/test_sentences.py` içindeki `CASES` listesine örnek bir cümle ekleyin. Bu, ilk katkı için en kolay iştir.

2. **Kod ile genişletin**: `Abbreviations.extend` metodu ile yeni bir `Abbreviations` nesnesi oluşturun ve `SentenceSplitter`'a verin.

```python
from turkrag.text import Abbreviations, SentenceSplitter, load_abbreviations

# Varsayılanları yükle ve genişlet
abbr = load_abbreviations()
yeni_abbr = abbr.extend(nonfinal=["yön", "örn"])

splitter = SentenceSplitter(abbreviations=yeni_abbr)
print(splitter.split("Yön. Kurulu toplandı. Örn. bir örnek."))
# ['Yön. Kurulu toplandı.', 'Örn. bir örnek.']
```

Bu sayede Türkçe metinlerde cümle bölme, tokenizasyon ve normalizasyon işlemlerini projenizin ihtiyacına göre hassas bir şekilde yapılandırabilirsiniz.
