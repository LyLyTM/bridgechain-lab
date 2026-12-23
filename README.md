# bridgechain-lab — Khôi phục bằng chứng cầu nối trong ngân sách KV cố định, census đồ chơi exact

Mô hình đồ chơi tự định nghĩa tường minh, lấy cảm hứng từ abstract của
*BridgeChain: Online Bridge-Evidence Recovery for Constant-Budget KV Cache
Compression* (Jinhua Cui, Sitong Wang, Shiqiang Nie, Song Liu, Debin Liu,
Laurence T. Yang; arXiv:2612.36074, nộp 22/12/2026). **Chỉ đọc abstract**
— lab này không tái lập cơ chế LSE/probed layers, quota theo head hay số
liệu recall/F1/TTFT của tác giả; mọi định nghĩa dưới đây là của lab.

## Mô hình

- Prompt gồm `H` mệnh đề chuỗi (thiếu một mệnh đề là hỏng đáp án
  multi-hop), `T` mệnh đề template (attention trực tiếp cao, vô ích) và
  `F` mệnh đề đệm. Mỗi mệnh đề có điểm attention trực tiếp rời rạc
  `{0,1,2}` với trọng số theo loại: chuỗi yếu `(5,3,1)`, template mạnh
  `(1,3,5)`, đệm đều `(3,3,3)`. Ngân sách giữ `k` slot.
- Chiến lược: **top-k trực tiếp**; **bridge tracing** — nhận diện mệnh đề
  chuỗi qua liên kết thực thể rồi hoán đổi một-một vào thay slot điểm
  thấp đang giữ, tối đa `quota` lần hoán đổi, có/không **bảo vệ** mệnh
  đề chuỗi đã giữ khỏi bị hoán đổi ra; **oracle** (giữ tối đa mệnh đề
  chuỗi mà ngân sách cho phép). Chỉ số: recall chuỗi và tỉ lệ **đủ toàn
  chuỗi** (full-chain).
- Census exact `Fraction` trên mọi gán điểm (mặc định H=3,T=4,F=2), cộng
  census nhiễu truy vết (xác suất phát hiện, ứng viên giả, thứ tự xử lý),
  census đứt liên kết theo vị trí, và Monte Carlo có seed (float, ghi rõ)
  cho prompt lớn.

Chạy test: `python3 -m unittest discover -s tests` (20 test, ~9 giây).
Benchmark 8 bảng: `python3 -m benchmarks.bench` (~30 giây).
Thư viện chuẩn thuần.

## Phát hiện chính (số liệu từ benchmark)

- **Recall che giấu hỏng toàn chuỗi.** Census k=7 (ngân sách rộng): top-k
  recall 73,13% nhưng đủ chuỗi chỉ 35,97%. Sim prompt 100 mệnh đề,
  H=5, k=16: recall top-k 11,37%, đủ chuỗi **0,00%** — và recall gần như
  không đổi theo H (2→8) trong khi đủ chuỗi sụp về 0. Đo recall thực thể
  mà không đo đủ chuỗi sẽ đánh giá quá cao compressor trực tiếp.
- **Bảo vệ slot chuỗi đã giữ là quyết định, không phải chi tiết.** Hoán
  đổi ngây thơ (thay slot điểm thấp nhất bất kể loại) tự đá mệnh đề chuỗi
  đã giữ ra ngoài — vì chính chúng là slot điểm thấp nhất. Census k=4:
  có bảo vệ đủ chuỗi 100%, không bảo vệ chỉ **8,11%** (recall 52,65%),
  cùng số lần hoán đổi 2,125. Đây là dạng đồ chơi của "không ghi đè bằng
  chứng trên chuỗi" trong abstract.
- **Quota hoán đổi là nút thắt thật.** Phân phối số mệnh đề chuỗi bị
  top-k bỏ sót (k=4): 0: 1,24%, 1: 17,08%, 2: 49,56%, 3: 32,11% — quota
  phải cỡ số bị sót điển hình, không phải 1. Quota 1: đủ chuỗi 18,33%;
  quota 2: 67,89%; quota 3: 100%. Sim H=5: quota 3 cho recall 71,13%
  nhưng đủ chuỗi chỉ 10,13%; cần trung bình 4,43 lần hoán đổi cho chuỗi
  5 hop (top-k gần như không giữ mệnh đề chuỗi nào).
- **Ngân sách dưới độ dài chuỗi thì không phép màu nào cứu đủ chuỗi:**
  k<H, bridge = oracle về recall (k/H) nhưng đủ chuỗi đúng 0. Truy vết
  chỉ phân bổ lại ngân sách, không tạo thêm slot.
- **Nhiễu phát hiện chặn trên theo lũy thừa, nhưng top-k đệm một phần.**
  Xác suất phát hiện mỗi mệnh đề p=0,8 (H=3): đủ chuỗi 69,29%, cao hơn
  p^H=51,2% vì một số mệnh đề chuỗi đã nằm sẵn trong top-k; p=0,5 còn
  34,83%. Recall giảm chậm hơn nhiều (88,66% ở p=0,8) — lại là recall
  che giấu.
- **Ứng viên giả chỉ tốn hoán đổi nếu xử lý sau; xử lý trước thì ăn
  quota.** Quota=2, mọi template đều là ứng viên giả: xử lý sau ứng viên
  thật — recall/đủ chuỗi y hệt không nhiễu (96,31%/88,94%), chỉ tốn thêm
  hoán đổi (1,59→2,00); xử lý trước — đủ chuỗi tụt 88,94% → **59,02%**.
  Thứ tự ưu tiên ứng viên quan trọng ngang chất lượng nhận diện khi quota
  chật.
- **Đứt liên kết gần neo giết gần hết chuỗi.** Truy vết ngược từ neo ở
  đuôi (H=4): đứt tại mệnh đề cuối (sát neo) đủ chuỗi còn 1,31%, đứt ở
  đầu chuỗi còn 55,63% — phần chuỗi phía neo vẫn cứu được. Lưu ý trung
  thực: truy vết xuôi/ngược cùng số mệnh đề tới được cho số khác nhau
  (35,59% so 55,63% ở 3 mệnh đề tới được) thuần do phá hoà theo chỉ số
  trong mô hình điểm rời rạc — hiệu ứng vị trí thật cần điểm liên tục để
  tách khỏi artefact phá hoà.
- **Khoảng cách điểm quyết định chi phí truy vết.** Chuỗi càng yếu
  tương đối so template, số hoán đổi cần càng tiến về H (chuỗi rất yếu:
  2,74/3; template rất mạnh: 2,56/3; chuỗi mạnh: 0,26/3 và top-k tự đủ
  chuỗi 76,19%). Overhead của khôi phục tỉ lệ với độ "vô hình" của bằng
  chứng cầu nối trước attention trực tiếp.
- **Điểm rời rạc bão hoà:** sim k=8→24 recall top-k không đổi (11,37%)
  vì số mệnh đề điểm tối đa đã vượt ngân sách — tăng ngân sách chỉ có
  tác dụng khi vượt qua khối điểm hoà. Điểm attention thật liên tục sẽ
  mềm hơn, nhưng hiện tượng "ngân sách tăng mà recall đứng yên" là cảnh
  báo khi đọc đường cong nén.

## English summary

Toy exact-census lab inspired only by the abstract of BridgeChain
(arXiv:2612.36074); no author mechanism or numbers are reproduced. A
prompt holds H chain clauses (all required), T high-direct-attention
template clauses and F fillers with discrete scores; a constant budget of
k slots is filled by direct top-k, by bridge tracing with one-to-one
swaps under a quota, or by an oracle. Findings: entity recall masks
full-chain failure (73% recall vs 36% full-chain at generous budget; 0%
full-chain in 5-hop simulation); protecting already-retained chain slots
during swaps is decisive (100% vs 8.11% full-chain, same swap count,
because naive victim choice evicts the low-score chain clauses
themselves); the swap quota must match the typical number of missed
chain clauses (quota 1: 18.33% full-chain, quota 3: 100%); budget below
chain length caps full-chain at exactly 0 for every strategy; detection
noise caps full-chain near p^H, cushioned by clauses already in top-k;
false candidates cost only extra swaps when processed after true ones
but eat the quota when processed first (full-chain 88.94% → 59.02%);
a broken link next to the anchor destroys nearly the whole chain
(1.31% full-chain) while a far break leaves the anchor-side segment
recoverable.

## Giới hạn

Chỉ đọc abstract; điểm attention rời rạc 3 mức và phá hoà theo chỉ số tạo
artefact bão hoà/vị trí đã ghi rõ; truy vết trong lab nhận diện mệnh đề
chuỗi trực tiếp (không mô hình hoá LSE reconstruction, probed layers,
quota theo head, hay suppress template interference của tác giả); census
exact chỉ ở quy mô nhỏ, prompt lớn là Monte Carlo float có seed. Hướng
v0.2: đọc toàn văn đối chiếu cơ chế quota/anchor thật, điểm liên tục,
nhiều chuỗi tranh ngân sách, quota theo head và hợp nhất nhiều head,
chi phí tính lại khi hoán đổi, truy vết hai chiều gặp nhau ở giữa.
