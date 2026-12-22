# DocSearch Lite fixtures

Fixture ini berisi dokumen sintetis pendek untuk menguji ingest dan ranking tanpa data pribadi atau dependensi eksternal. Enam dokumen berada di `sample_data/english/` dan `sample_data/indonesian/`; masing-masing mempunyai kosakata khas agar query yang diusulkan dapat dikaitkan dengan satu dokumen yang diharapkan.

## Schema manifest

`manifest.json` mempunyai satu properti `documents`, yaitu array objek. Setiap objek mewakili satu dokumen dan mempunyai field:

- `path`: path `.txt` relatif terhadap root repository, dengan pemisah `/`.
- `language`: `en` untuk bahasa Inggris atau `id` untuk bahasa Indonesia.
- `title`: judul dokumen yang dapat dibaca manusia.
- `suggested_query`: query yang didukung isi dokumen dan dimaksudkan untuk pemeriksaan relevansi.
- `expected_file`: nama basename file `.txt` yang harus menjadi hasil paling relevan untuk `suggested_query`.

Manifest tidak menentukan formula tokenisasi, chunking, atau pembobotan. Field tersebut hanya menyediakan pasangan dokumen, query, dan hasil relevansi yang diharapkan untuk test canonical API/ranking.

## Fixture invalid

`invalid/empty.txt` sengaja dibuat kosong sebagai fixture input kosong yang kecil dan aman. File ini tidak termasuk daftar dokumen di manifest.
