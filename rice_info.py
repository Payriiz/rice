"""Basis pengetahuan Sistem Informasi Jenis Beras untuk 5 kelas CNN."""

RICE_INFO = {
    "Arborio": {
        "nama": "Beras Arborio",
        "kelompok_bentuk": "Bulir Pendek–Sedang & Berisi (Short/Medium-Grain)",
        "asal": "Italia (Lembah Po, Piedmont & Lombardy)",
        "varietas_serupa": [
            {"nama": "Beras Ipsala", "perbedaan": "Tekstur lebih pulen lembut & butir utuh; cocok untuk Pilav Turki/Dolma, bukan Risotto creamy."},
            {"nama": "Beras Karacadağ", "perbedaan": "Lebih padat & gurih dari tanah vulkanik; lebih cocok untuk hidangan berkuah/semur daging."},
        ],
        "karakteristik_visual": (
            "Bulir pendek hingga sedang dengan bentuk agak lebar dan membulat. "
            "Memiliki titik putih keruh (chalky) di bagian tengah butiran yang kaya pati amilopektin."
        ),
        "tekstur_masak": "Lembut, creamy, dan sedikit kenyal di bagian tengah (al dente).",
        "kandungan_gizi": {
            "energi": "± 350 kkal / 100 g",
            "karbohidrat": "± 78 g (tinggi pati amilopektin)",
            "protein": "± 6.5 – 7.0 g",
            "serat": "± 1.3 g",
            "lemak": "± 0.6 g",
            "mineral_vitamin": "Vitamin B1 (Tiamin), Vitamin B3 (Niasin), Zat Besi, dan Magnesium",
        },
        "manfaat": [
            "Sumber energi cepat yang mudah dicerna tubuh berkat kandungan amilopektin tinggi.",
            "Secara alami bebas gluten sehingga aman untuk penderita intoleransi gluten atau penyakit celiac.",
            "Kandungan natrium yang sangat rendah mendukung pola makan rendah garam.",
            "Mengandung vitamin B kompleks yang membantu metabolisme energi seluler.",
        ],
        "kecocokan_masakan": [
            "Risotto (hidangan klasik Italia yang membutuhkan tekstur creamy)",
            "Arancini (bola nasi goreng isi keju/ragù)",
            "Rice Pudding / Puding Beras manis",
            "Paella (sebagai alternatif pengganti beras Bomba)",
        ],
        "tips_memasak": (
            "Jangan dicuci terlalu bersih sebelum dimasak agar lapisan pati permukaan tetap terjaga "
            "untuk menghasilkan tekstur creamy alami. Masak dengan menuang kaldu hangat sedikit demi sedikit sambil diaduk."
        ),
    },
    "Basmati": {
        "nama": "Beras Basmati",
        "kelompok_bentuk": "Bulir Panjang & Ramping (Long-Grain)",
        "asal": "India & Pakistan (Kaki Pegunungan Himalaya)",
        "varietas_serupa": [
            {"nama": "Beras Jasmine", "perbedaan": "Sedikit lebih pendek & hasilnya pulen lembut/agak lengket; lebih cocok untuk nasi harian atau nasi goreng Asia."},
        ],
        "karakteristik_visual": (
            "Bulir ekstra panjang, sangat ramping, dan berujung meruncing. "
            "Saat dimasak, panjang butirannya dapat memuai hingga dua kali lipat tanpa melebar."
        ),
        "tekstur_masak": "Pera (fluffy), ringan, terpisah antar butir, dan beraroma wangi khas kacang/pandan.",
        "kandungan_gizi": {
            "energi": "± 356 kkal / 100 g",
            "karbohidrat": "± 77 g (indeks glikemik rendah–sedang: 50–58)",
            "protein": "± 7.5 – 8.5 g",
            "serat": "± 1.4 – 2.0 g",
            "lemak": "± 0.5 g",
            "mineral_vitamin": "Zat Besi, Zinc, Folat (Vitamin B9), Tiamin, dan Selenium",
        },
        "manfaat": [
            "Memiliki indeks glikemik lebih rendah dibanding beras putih biasa, membantu menjaga kestabilan gula darah.",
            "Bebas kolesterol dan sangat rendah lemak jenuh, baik untuk kesehatan jantung.",
            "Kandungan serat membantu memperlancar pencernaan dan memberi rasa kenyang lebih lama.",
            "Kaya vitamin B dan zat besi untuk mendukung produksi sel darah merah.",
        ],
        "kecocokan_masakan": [
            "Nasi Biryani (India/Pakistan)",
            "Nasi Kebuli, Nasi Mandhi, dan Nasi Kabsah (Timur Tengah)",
            "Pulao / Pilaf berbumbu rempah",
            "Pendamping hidangan kari, tandoori, dan tumisan berbumbu kuat",
        ],
        "tips_memasak": (
            "Cuci lembut lalu rendam selama 20–30 menit sebelum dimasak agar butiran memanjang maksimal "
            "dan tidak mudah patah. Gunakan rasio air sekitar 1 : 1.5 hingga 1 : 1.75."
        ),
    },
    "Ipsala": {
        "nama": "Beras Ipsala",
        "kelompok_bentuk": "Bulir Pendek–Sedang & Berisi (Short/Medium-Grain)",
        "asal": "Distrik Ipsala, Provinsi Edirne, Turki",
        "varietas_serupa": [
            {"nama": "Beras Arborio", "perbedaan": "Lebih tinggi amilopektin sehingga menghasilkan tekstur sangat creamy untuk Risotto."},
            {"nama": "Beras Karacadağ", "perbedaan": "Butir sedikit lebih bulat & padat; cocok untuk masakan berkuah kental atau kaldu daging."},
        ],
        "karakteristik_visual": (
            "Bulir berukuran sedang hingga besar, berbentuk oval berisi dengan permukaan halus "
            "dan warna putih cerah merata."
        ),
        "tekstur_masak": "Pulen, lembut, sedikit kenyal, namun butirannya tetap utuh dan tidak mudah hancur.",
        "kandungan_gizi": {
            "energi": "± 352 kkal / 100 g",
            "karbohidrat": "± 78 g",
            "protein": "± 6.8 – 7.4 g",
            "serat": "± 1.2 g",
            "lemak": "± 0.6 g",
            "mineral_vitamin": "Kalium, Fosfor, Magnesium, serta Vitamin B1 dan B6",
        },
        "manfaat": [
            "Memberikan pasokan energi seimbang untuk aktivitas harian.",
            "Tekstur lembutnya ramah bagi sistem pencernaan, cocok untuk anak-anak hingga lansia.",
            "Bebas gluten dan rendah lemak sehingga mudah dikombinasikan dengan berbagai menu sehat.",
            "Mengandung mineral fosfor dan magnesium yang berperan dalam kesehatan tulang dan otot.",
        ],
        "kecocokan_masakan": [
            "Pilav khas Turki (nasi mentega dengan orzo/bihun)",
            "Dolma & Sarma (isian paprika, terong, atau daun anggur)",
            "Sütlaç (puding susu beras khas Turki)",
            "Nasi putih pendamping kebab, daging panggang, dan sup kacang",
        ],
        "tips_memasak": (
            "Bilas 2–3 kali hingga air cucian agak jernih, lalu rendam 15 menit dalam air hangat sedikit garam. "
            "Menumis sebentar dengan mentega atau minyak zaitun sebelum direbus akan membuat butiran lebih harum dan berkilau."
        ),
    },
    "Jasmine": {
        "nama": "Beras Jasmine (Hom Mali)",
        "kelompok_bentuk": "Bulir Panjang & Ramping (Long-Grain)",
        "asal": "Thailand & Asia Tenggara",
        "varietas_serupa": [
            {"nama": "Beras Basmati", "perbedaan": "Lebih panjang & ramping, hasil masaknya pera/terpisah (fluffy), dan indeks glikemiknya lebih rendah; cocok untuk Biryani/Kebuli."},
        ],
        "karakteristik_visual": (
            "Bulir panjang dan ramping (sedikit lebih pendek dan lebih lebar dari Basmati), "
            "berwarna putih agak bening/transparan dengan aroma bunga melati yang lembut."
        ),
        "tekstur_masak": "Sangat lembut, pulen, sedikit lengket, dan harum.",
        "kandungan_gizi": {
            "energi": "± 360 kkal / 100 g",
            "karbohidrat": "± 79 g",
            "protein": "± 6.5 – 7.2 g",
            "serat": "± 1.0 – 1.4 g",
            "lemak": "± 0.4 g",
            "mineral_vitamin": "Niasin (Vitamin B3), Tiamin (Vitamin B1), Zat Besi, dan Mangan",
        },
        "manfaat": [
            "Sumber energi utama yang cepat diserap tubuh untuk mendukung produktivitas.",
            "Mengandung senyawa aromatik alami (2-acetyl-1-pyrroline) yang meningkatkan selera makan.",
            "Bebas gluten dan rendah natrium, aman untuk diet harian.",
            "Mudah dicerna sehingga cocok sebagai makanan pokok keluarga.",
        ],
        "kecocokan_masakan": [
            "Nasi putih harian (hidangan Nusantara, Thailand, dan Asia Timur)",
            "Nasi Goreng, Nasi Uduk, dan Nasi Kuning",
            "Pendamping Tom Yum, Kari Hijau/Merah Thailand, dan Capcay",
            "Khao Pad (nasi goreng khas Thailand)",
        ],
        "tips_memasak": (
            "Tidak perlu direndam lama; cukup cuci bersih 1–2 kali agar aroma melatinya tidak hilang. "
            "Gunakan rasio air sekitar 1 : 1.25 hingga 1 : 1.5 untuk hasil pulen yang pas."
        ),
    },
    "Karacadag": {
        "nama": "Beras Karacadağ",
        "kelompok_bentuk": "Bulir Pendek–Sedang & Berisi (Short/Medium-Grain)",
        "asal": "Wilayah Gunung Vulkanik Karacadağ, Diyarbakır, Turki Tenggara",
        "varietas_serupa": [
            {"nama": "Beras Arborio", "perbedaan": "Lebih creamy karena pati amilopektin tinggi; khas untuk Risotto & Arancini Italia."},
            {"nama": "Beras Ipsala", "perbedaan": "Lebih lembut dan putih cerah; populer untuk Pilav mentega dan Dolma khas Turki."},
        ],
        "karakteristik_visual": (
            "Bulir pendek hingga sedang yang tampak lebih tebal, berisi, dan sedikit membulat, "
            "dengan warna putih agak kusam/alami karena dibudidayakan di tanah basal vulkanik."
        ),
        "tekstur_masak": "Padat, gurih alami, sedikit kenyal, dan mampu menyerap bumbu kuah dengan sangat baik.",
        "kandungan_gizi": {
            "energi": "± 348 kkal / 100 g",
            "karbohidrat": "± 75 g",
            "protein": "± 7.5 – 8.2 g (relatif tinggi untuk beras putih)",
            "serat": "± 1.8 g",
            "lemak": "± 0.8 g",
            "mineral_vitamin": "Kaya mineral alami (Zat Besi, Zinc, Kalium, Magnesium) dari tanah vulkanik",
        },
        "manfaat": [
            "Kandungan protein dan mineral mikro yang lebih kaya berkat tanah vulkanik kaya basal.",
            "Membantu memberikan rasa kenyang lebih tahan lama karena kepadatan nutrisinya.",
            "Bebas bahan kimia sintetis pada budidaya tradisional dan bebas gluten.",
            "Mendukung pemulihan energi dan fungsi otot berkat profil asam amino dan mineralnya.",
        ],
        "kecocokan_masakan": [
            "Pilav tradisional Turki Timur (dimasak dengan kaldu daging atau mentega)",
            "Nasi pendamping semur daging, lamb shank, dan hidangan berkuah kental",
            "Perde Pilavı (nasi panggang berbalut pastry khas Turki)",
            "Sup krim beras dan hidangan panggang oven",
        ],
        "tips_memasak": (
            "Karena teksturnya lebih padat, rendam dalam air hangat bergaram selama 25–30 menit sebelum dimasak. "
            "Gunakan rasio air atau kaldu sekitar 1 : 1.75 agar matang merata hingga ke inti butir."
        ),
    },
}
