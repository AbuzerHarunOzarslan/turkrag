TürkRAG v0.1.0 yayında: Türkçe RAG sistemleri için açık kaynak bir Python kütüphanesi ve benchmark (`pip install turkrag`).

TürkRAG, LangChain ve LlamaIndex'in yerini almıyor, onların üstüne Türkçe bir katman ekliyor: kısaltmaları tanıyan bir cümle bölücü, cümleyi ortadan bölmeyen chunker'lar ve kök bulmalı BM25.

Türkçe metinlerde arama yaparken hangi seçimlerin gerçekten işe yaradığını ölçtük. TurHistQuAD veri kümesinin 1.024 sorusu üzerinde 96 yapılandırmayı denedik ve farkları eşli bootstrap ve Holm düzeltmesiyle sınadık. Her karşılaştırmayı `turkrag-bench compare` ile kendiniz tekrarlayabilirsiniz.

Fark yaratanlar (nDCG@10):
📄 Cümle tabanlı parçalama, bütün belgeyi indekslemeye göre +0.083
🔤 Kök bulma, BM25'i 12 karşılaştırmanın 12'sinde iyileştirdi (+0.016 ile +0.035 arası)
🧠 multilingual-e5-base, Türkçe BERT modelinden +0.114 önde

Fark yaratmayanlar: Hibrit arama en iyi vektör aramadan anlamlı biçimde iyi çıkmadı. Kök bulmalı BM25 de vektör aramayla aynı düzeyde, üstelik 20 kat hızlı.

Sınırlılık: tek veri kümesi. Yeni Türkçe veri kümeleri ve modellerle katkıya açığız; 15 "good first issue" hazır.

https://github.com/AbuzerHarunOzarslan/turkrag

#NLP #RAG #AçıkKaynak #TürkçeNLP
