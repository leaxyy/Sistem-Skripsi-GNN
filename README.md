# Sistem Analisis Reply Graph X dan Threads Berbasis GNN

Sistem ini sudah dirombak untuk mengikuti desain data penelitian terbaru:
perbandingan utama dilakukan dengan jenis interaksi yang sama, yaitu **reply**.
Graf utama tidak lagi memakai retweet X sebagai pembanding Threads, melainkan
membentuk edge:

```text
user pembalas -> post asal
relation = reply
```

Dengan skema ini, X dan Threads tetap seimbang secara metodologi karena
keduanya dianalisis melalui interaksi balasan/komentar.

## Status Data Penelitian

Data X reply final sudah disertakan pada folder:

```text
data/interactions/x_reply_edges_final_1449.csv
data/interactions/x_reply_detail_final_1449.csv
data/interactions/x_reply_source_summary_final_471.csv
```

Ringkasan X final:

```text
Top 500 tweet X
Max 3 reply/tweet
1449 reply bersih
471 source tweet menghasilkan output
29 source tweet tidak menghasilkan output
```

Data Threads reply belum wajib saat menjalankan sistem. Dashboard dapat berjalan
dengan X saja, lalu Threads bisa diunggah setelah hasil scraping selesai.

## Input Dashboard

Input utama:

```text
Raw X 5000 CSV                    wajib, sebagai data postingan X
Raw Threads 5000 CSV              wajib, sebagai data postingan Threads
X reply edges CSV                 wajib, sebagai data interaksi X
Threads reply edges CSV           wajib, sebagai data interaksi Threads
```

Format edge yang disarankan:

```text
platform,source,target,relation,edge_id,created_at,weight,
source_post_id,interaction_id,in_reply_to_id,is_direct_reply_to_source
```

Contoh node dan edge:

```text
source = x_user_username
target = x_post_123456789
relation = reply
```

## Metode yang Diimplementasikan

1. Membaca file reply edge X dan/atau Threads.
2. Menormalisasi edge ke format user -> post.
3. Membentuk node dengan dua tipe: `user` dan `post`.
4. Membentuk graf berarah berbobot.
5. Menghitung metrik SNA: node, edge, density, degree centrality, komponen,
   direct reply, nested reply, dan metrik pendukung.
6. Melatih Graph Autoencoder dengan encoder GCN untuk menghasilkan embedding.
7. Mengekspor nodes, edges, top nodes, summary, dan hasil GNN ke ZIP.

## Menjalankan Sistem

Gunakan Python 3.11, lalu dari folder proyek:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Klik **Jalankan analisis** untuk memakai data contoh. Data contoh X memakai
file final X reply, sedangkan Threads memakai sample kecil hanya untuk uji coba
sistem sampai data Threads asli selesai.

## Menjalankan Pengujian

```powershell
python -m unittest discover -s tests -v
```

## Struktur Data Contoh

Seluruh data contoh aplikasi berada di folder `data`:

- `data/posts/`: data postingan X dan Threads beserta atributnya.
- `data/interactions/`: data reply yang digunakan untuk membentuk graf.
- `data/sample_*.csv`: data kecil untuk pengujian otomatis.

## Struktur Hasil Ekspor

```text
comparison_metrics.csv              jika X dan Threads sama-sama tersedia
research_objective_3_comparison.csv ringkasan SNA dan evaluasi GNN X vs Threads
x/
  nodes.csv
  edges.csv
  top_nodes.csv
  summary.json
  preprocessing_report.json
  network_largest_component.png     graf komponen jaringan terbesar
  network_top_150_nodes.png         graf 150 node berbobot tertinggi
  gnn_embeddings.csv                jika GNN sudah dilatih
  gnn_evaluation.json               jika GNN sudah dilatih
threads/
  nodes.csv
  edges.csv
  top_nodes.csv
  summary.json
  preprocessing_report.json
  network_largest_component.png     graf komponen jaringan terbesar
  network_top_150_nodes.png         graf 150 node berbobot tertinggi
```

## Catatan Metodologi

Retweet detail X tidak dipakai sebagai dasar perbandingan utama karena Threads
belum memiliki detail repost pengguna yang setara. Retweet X dapat tetap
dipakai sebagai analisis tambahan, tetapi graf perbandingan utama harus berbasis
reply agar jenis interaksi antarkedua platform sama.

## Deployment Publik

Proyek dapat dijalankan melalui Streamlit Community Cloud dengan entrypoint
`app.py`. Gunakan Python 3.11 dan pastikan seluruh data contoh yang dirujuk oleh
aplikasi ikut tersedia di repository.

1. Buat repository GitHub privat dan unggah isi proyek.
2. Hubungkan repository tersebut di `share.streamlit.io`.
3. Pilih branch `main`, file `app.py`, dan Python 3.11.
4. Deploy, uji analisis serta GNN, lalu ubah akses aplikasi menjadi publik.

Setiap sesi browser memperoleh nama ekspor ZIP yang berbeda agar hasil unggahan
antar-pengguna tidak saling tertukar. Berkas ekspor yang berumur lebih dari 24
jam dibersihkan otomatis ketika ekspor baru dibuat.

Data contoh berisi data media sosial. Tinjau kebutuhan anonimisasi dan jangan
menyimpan token API, kata sandi, atau data privat di repository.

File lama `app_legacy_actor_graph.py` tetap disimpan jika ingin melihat pipeline
awal berbasis actor-to-actor dari CSV post mentah.
