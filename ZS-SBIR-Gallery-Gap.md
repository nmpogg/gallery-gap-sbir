# Khi hai lớp gây nhầm trên những sketch khác nhau

**Đề xuất sau SG-SPL · ZS-SBIR theo lớp · 01/01/2027**

Tên làm việc — *Which Sketches Fail Together? Learning from Distractor Interactions in Zero-Shot Sketch-Based Image Retrieval*

## 1. Quyết định nghiên cứu

Thử nghiệm đáng chạy đầu tiên chỉ cần embedding đã trích xuất trên các lớp validation. Giữ ảnh PNG, nhãn lớp, danh sách train/test và cosine similarity lúc truy hồi. Không cần cặp sketch–photo chính xác theo cá thể hay chuỗi nét. Nếu xác nhận được giả thuyết, thêm một hàm mất mát vào lúc train. Mã đi kèm có phép kiểm tra trước khi train và hàm loss PyTorch, chưa tích hợp vào trainer.

**Giả thuyết.** Khi nhiều phác thảo của cùng một lớp thể hiện các chi tiết khác nhau, hai lớp ảnh sai có thể gây nhầm trên hai nhóm người vẽ khác nhau. Trên truy vấn bằng ảnh chụp, lỗi do hai lớp đó có thể lại tập trung ở cùng nhóm ảnh. Sự khác biệt này có thể gây mất AP ngay cả khi mỗi lớp sai có mức ảnh hưởng trung bình giống hệt nhau ở hai phương thức.

Không có ID người vẽ thì chỉ được gọi đây là khác biệt giữa các truy vấn. Không suy diễn về danh tính, phong cách hay nhân quả. Do encoder chấm từng ảnh độc lập, thêm ảnh không làm thay đổi cosine của các ảnh cũ. Tương tác xảy ra trong thứ hạng và phép lấy trung bình AP.

## 2. Phản ví dụ có thể kiểm tra bằng tay

Một lớp đích, một ảnh đúng trong gallery, hai lớp sai A và B, mỗi lớp có một ảnh. Bốn truy vấn độc lập thuộc cùng lớp đích. Số 1 biểu thị ảnh sai có điểm cao hơn ảnh đúng.

| Truy vấn | A | B | AP với cả A và B |
|---|---:|---:|---:|
| Sketch 1 | 1 | 0 | 1/2 |
| Sketch 2 | 0 | 1 | 1/2 |
| Photo 1 | 1 | 1 | 1/3 |
| Photo 2 | 0 | 0 | 1 |

Khi xét riêng A hoặc B, cả hai phương thức đạt mAP 0,75. Khi đưa cả hai vào, sketch đạt 0,50 và photo đạt 2/3. Khoảng cách bằng 1/6, tức 16,67 điểm phần trăm. Đây là phản ví dụ toán học, không phải mức cải thiện dự kiến trên Sketchy. Hai lớp đều khó ở mức cá nhân. Điều bị bỏ sót là **khác biệt giữa hai phương thức khi ghép lớp**.

## 3. Cách tính

Một episode lấy một lớp đích. Có $Q$ sketch, $R$ ảnh truy vấn tham chiếu và $P$ ảnh đúng, hai nhóm ảnh không được trùng. Rút $C$ lớp khác, mỗi lớp $M$ ảnh. Cùng một gallery phục vụ mọi truy vấn trong episode. Không dùng nhãn lớp test để tạo đầu vào truy hồi.

Với mỗi phương thức $m$, mỗi truy vấn $q$, sắp $P$ ảnh đúng theo điểm giảm dần. Đặt $n_{mqjc}$ là số ảnh thuộc lớp sai $c$ vượt ảnh đúng thứ $j$ của truy vấn này. Ở bản rời rạc, tính trường hợp hòa theo quy ước ảnh sai đứng trước.

$$
D_m(S)=\underset{q,j}{\mathrm{mean}}\,
\frac{\sum_{c\in S}n_{mqjc}}{j+\sum_{c\in S}n_{mqjc}},
\qquad
G(S)=D_\mathrm{sk}(S)-D_\mathrm{ph}(S).
$$

Vì thứ hạng toàn cục của ảnh đúng thứ $j$ là $j+\sum_c n_{mqjc}$, đại lượng $D$ bằng $1-\mathrm{mAP}$ trên episode khi tính toàn bộ thứ hạng, không lọc dấu điểm. $G$ dương nghĩa là truy hồi sketch kém hơn truy hồi ảnh. Với mỗi cặp có thể đo $G(AB)-G(A)-G(B)$, nhưng riêng hiệu này vẫn chứa tác động phi tuyến của AP.

### Đối chứng giữ nguyên độ khó từng lớp

Giữ nguyên ma trận đếm của A. Hoán vị thứ tự các truy vấn của B trong mỗi phương thức, giữ nguyên cả hàng gồm mọi $j$. Cách này bảo toàn toàn bộ phân phối số đếm của từng lớp và AP khi chỉ có lớp đó. Nó phá sự tương ứng giữa các lỗi trên cùng truy vấn. Có thể tính kỳ vọng chính xác, không cần sinh hoán vị ngẫu nhiên.

$$
D_m^{\mathrm{ind}}(A,B)=
\underset{q,q',j}{\mathrm{mean}}\,
\frac{n_{mqjA}+n_{mq'jB}}{j+n_{mqjA}+n_{mq'jB}} .
$$

$$
E_{AB} = G(AB) -
\left[D_\mathrm{sk}^{\mathrm{ind}}(A,B)-D_\mathrm{ph}^{\mathrm{ind}}(A,B)\right].
$$

$q,q'$ chạy độc lập qua mọi cặp có thứ tự trong cùng phương thức, kể cả $q=q'$. Đây là kỳ vọng của một phép hoán vị trên số đếm, chưa chắc tạo ra được một gallery ảnh thật. Điểm số $E$ dương lớn cho biết phần chênh lệch AP vượt mức dự kiến từ phân phối lỗi từng lớp. Chỉ số này cũng có thể xuất hiện do chất lượng chung của truy vấn. Đối chứng mạnh hơn là hoán vị trong từng tầng độ khó ước lượng từ một nhóm lớp khác, không dùng A và B để phân tầng.

### Kết quả giải thích bằng hiệp phương sai

Nếu $P=M=1$, đặt $X,Y$ là hai chỉ báo ảnh A và B vượt ảnh đúng. Khi đó

$$
\frac{X+Y}{1+X+Y}=\frac{X+Y}{2}-\frac{XY}{3}.
$$

Suy ra $E_{AB}=(\mathrm{Cov}_{ph}(X,Y)-\mathrm{Cov}_{sk}(X,Y))/3$, dùng hiệp phương sai thực nghiệm với mẫu số bằng số truy vấn. Phản ví dụ ở trên cho hai covariance bằng $1/4$ và $-1/4$.

Với nhiều ảnh, dùng $j/(j+n)=\int_0^1 j t^{j-1}t^n\,dt$ để thu được

$$
D_m(AB)-D_m^{\mathrm{ind}}(A,B)=
-\frac1P\sum_{j=1}^P\int_0^1 j t^{j-1}
\mathrm{Cov}_q(t^{n_{mqjA}},t^{n_{mqjB}})\,dt.
$$

Như vậy ta biết chính xác đại lượng đang đo. Đồng nhất thức này không tự chứng minh rằng có tín hiệu có ích trên dữ liệu thật.

## 4. Cách học

Khi train, thay chỉ báo vượt hạng bằng $\sigma((s_\mathrm{neg}-s^+_j)/\tau)$. Sắp thứ tự ảnh đúng theo cosine như cũ. Dùng ký hiệu dấu ngã cho các đại lượng làm trơn. Với mỗi episode,

$$
w_{AB}=\mathrm{softmax}_{A<B}\left(\mathrm{stopgrad}(\widetilde E_{AB})/T\right),
\qquad
\mathcal L_\mathrm{gap}=\sum_{A<B}w_{AB}[\widetilde G(AB)]_+ .
$$

$$
\mathcal L=\mathcal L_\mathrm{base}+\lambda\mathcal L_\mathrm{gap}.
$$

Dùng $E$ để ưu tiên cặp và tối ưu chênh lệch thực $G$. Tối ưu riêng $E$ có thể khiến mô hình tăng lỗi ở đối chứng. Tách gradient khỏi trọng số và cố định nhánh ảnh ở phép tính phụ. Nếu dùng encoder chung thì detach chỉ ngăn gradient trực tiếp trong bước đó. Cần lưu cố định embedding của ảnh tham chiếu lẫn gallery trong pilot, kiểm tra mAP tuyệt đối ở cả hai nhánh, tránh giảm gap bằng cách hạ chất lượng ảnh.

Trong baseline đã xem, training_step nhận một ảnh dương và một âm cho mỗi sketch. **Một lần gọi loss hiện tại chưa cung cấp đủ mẫu.** Cách rẻ nhất là cache embedding, giữ nguyên dataloader cũ và thử projection nhỏ ở nhánh sketch. Khi tích hợp, có thể gom sketch cùng lớp từ một batch phụ và lấy đặc trưng ảnh từ cache. Giữ nguyên batch NT-Xent vì hàm hiện tại coi mọi cặp ngoài đường chéo là âm. Không đưa nhiều cặp cùng lớp vào đó nếu chưa xử lý false negative.

Ví dụ mã gọi cho một lớp đích, với các biến là tensor đã chọn đúng nhãn.

~~~python
from gallery_gap import gallery_gap_loss

aux = gallery_gap_loss(sk, ref, pos, neg, tau=0.02, selection_temp=0.01)
loss = loss_base + lam * aux
~~~

| Biến | Kích thước thử đầu tiên | Nội dung |
|---|---|---|
| sk | 4 × D | Sketch cùng lớp, có gradient |
| ref | 4 × D | Ảnh query cùng lớp |
| pos | 4 × D | Ảnh gallery đúng lớp, khác ref |
| neg | 8 × 4 × D | 8 lớp sai, mỗi lớp 4 ảnh |

Một episode có 28 cặp. Chi phí phần hoán vị theo bậc $O((Q^2+R^2)PC^2)$, do đó dùng nhóm nhỏ. Khi chỉ có một truy vấn trong cả hai nhánh thì $E=0$. Các nhiệt độ trên là điểm khởi đầu, cần chọn trên lớp validation cùng với $\lambda$. Lúc inference chỉ dùng cosine giữa embedding sketch và ảnh.

## 5. Pilot quyết định có theo tiếp hay không

1. Với Sketchy-Ext-2, giữ nguyên 21 lớp test. Chia 104 lớp train thành nhóm học và nhóm validation theo lớp. Nếu checkpoint đã học cả 104 lớp, dùng CLIP gốc cho pilot đầu hoặc train lại đúng split. Dùng cùng ảnh PNG và preprocess thật.
2. Xuất một file NPZ chứa sk và ph là hai ma trận embedding, sk_y và ph_y là hai mảng nhãn số nguyên chung hệ mã. Mỗi ảnh gốc chỉ xuất hiện một lần. Nếu có nhiều sketch từ cùng ảnh, bản xác nhận cần chia nhóm theo ảnh tham chiếu để tránh rò rỉ. Script hiện tách theo hàng, không tự suy ra ID nguồn.
3. Chạy lệnh sau cho lớp validation. Với tham số mặc định, cần ít nhất 9 lớp hợp lệ, tối thiểu 8 sketch và 16 ảnh ở lớp đích.

~~~bash
python gallery_gap.py validation.npz --episodes 300 --classes 8 --m 4 --q 4
~~~

4. Nửa đầu chọn cặp theo $E$, $G$, độ khó riêng từng lớp cộng lại, mức mất AP chỉ từ sketch, hoặc đối chứng độc lập. Nửa sau giữ nguyên nhãn lớp nhưng thay toàn bộ ảnh và sketch. Cặp chọn theo $E$ cần tiếp tục có $E$ cao hơn đối chứng ngẫu nhiên. So sánh excess_retested với excess_random_mean. Kiểm tra cả gap_excess_choice để tránh ưu tiên cặp có $E$ lớn nhưng sketch vẫn tốt hơn ảnh.
5. gap_joint, gap_additive, gap_sk_only và gap_independent là chênh lệch mAP photo trừ sketch trên mẫu mới với từng cách chọn cặp. Số lớn hơn ở đây chỉ ra cặp khó hơn. Sau khi train, mục tiêu là tăng mAP sketch và giảm khoảng cách trên danh sách cặp cố định. different_choice_rate cho biết tần suất hai quy tắc chọn khác nhau, chưa phải bằng chứng phương pháp tốt hơn.
6. Chạy nhiều lần chia lớp, bootstrap ghép cặp theo lớp đích và lặp seed. 300 episode dùng lại lớp và mẫu nên không được coi là 300 quan sát độc lập. Script chỉ cung cấp trung bình chẩn đoán. Thử tăng số query lên 8 và 16 để kiểm tra nhiễu ước lượng.

**Tiêu chí dừng.** Nếu chọn theo $E$ không tái hiện hiệu ứng ngoài mẫu, hoặc xáo quan hệ giữa lỗi của A và B mà kết quả huấn luyện vẫn như cũ, không có bằng chứng cho cơ chế. Nếu mô hình chỉ học tốt hơn khi có nhiều ảnh âm, đối chứng Smooth-AP cùng ngân sách sẽ phát hiện điều này.

**Tiêu chí để nhắm A*.** Cần chứng minh tín hiệu ngoài mẫu, lợi ích vượt các phép chọn cặp cạnh tranh khi giữ nguyên ngân sách, và cải thiện trên gallery chuẩn hoặc các tập khó được định nghĩa trước. Nên có ít nhất hai backbone và khả năng chuyển giữa Sketchy, TU-Berlin và QuickDraw. Chỉ tăng nhẹ một mốc mAP không đủ để kết luận về tính mới.

## 6. So sánh công bằng và rủi ro trùng ý tưởng

| Công trình | Tiền lệ | Đối chứng bắt buộc |
|---|---|---|
| [MATHM](https://arxiv.org/abs/2112.07966) và [Mixed Species Augmentation and Bidirectional Mining](https://ieeexplore.ieee.org/document/11404181/) | Khai thác mẫu khó theo phương thức và hai hướng. | So với chọn hai lớp âm có điểm cao nhất riêng rẽ. |
| [Relation-Aware Meta-Learning](https://arxiv.org/abs/2412.00120) | Hai mẫu âm từ hai phương thức trong quadruplet. | Giữ số lượng ảnh âm, thay cách chọn cặp. |
| [MCG, IJCAI 2024](https://ijcai.org/proceedings/2024/0197.pdf) | Đo mức giống nhau của các lớp âm trong từng miền. Bảng 9 có photo-to-photo. | Kiểm tra độ tương đồng trung bình có giải thích được tín hiệu không. |
| [Smooth-AP](https://arxiv.org/abs/2007.12163) và [ROADMAP](https://arxiv.org/abs/2110.01445) | Học trực tiếp trên xấp xỉ AP. | Dùng cùng ảnh, cùng phép làm trơn, trọng số đều cho mọi cặp. |
| [HOBIT, ICML 2026](https://proceedings.mlr.press/v306/dutta26a.html) | Chọn batch khó bằng tối ưu tập hợp theo InfoNCE. | So sánh độ khó theo tập hợp mà không có đối chứng photo và hoán vị. |
| [On Hard Episodes in Meta-Learning](https://arxiv.org/abs/2110.11190) | Chọn episode khó trong meta-learning. | Huấn luyện chỉ với cặp gây mất AP sketch nhiều nhất. |
| [Kuncheva và Whitaker](https://machine-learning.martinsewell.com/ensembles/KunchevaWhitaker2003.pdf) | Đã nghiên cứu tương quan lỗi, cùng mắc lỗi và độ đa dạng giữa các classifier. | So với covariance hoặc double fault nhị phân, không dùng AP theo mọi hạng. |
| [When Hard Negatives Give Away the Answer](https://arxiv.org/abs/2612.23813) | Gallery chọn quanh một đáp án có thể mang tín hiệu thiên lệch. | Đổi vai trò lớp đích, giữ gallery chính thức, chấm cả bộ cặp do mô hình khác chọn. |

Phần có thể bảo vệ là đo phần chênh lệch AP liên phương thức còn lại sau khi giữ nguyên phân phối lỗi theo lớp và phá sự trùng lặp trên từng truy vấn, rồi kiểm tra nó như tín hiệu huấn luyện có chuyển được sang lớp chưa thấy. Không tuyên bố phát minh hard mining, Smooth-AP, phép hoán vị hay covariance. Đối chiếu theo tìm kiếm có mục tiêu trên ZS-SBIR, metric learning, retrieval, batch selection, meta-learning và ensemble diversity. Không bảo đảm không có nghiên cứu trùng lặp chưa công bố hoặc chưa được lập chỉ mục.

**Tách chỉ số.** Phép tính trong module dùng mọi ảnh đúng và không lọc dấu cosine. Trong bản baseline đã cung cấp, compute_retrieval_metrics_batched lọc điểm không dương cho AP và lấy trung bình trên các hit còn lại trong top-k. Hàm thường gọi TorchMetrics. Phải giữ evaluator gốc, kiểm tra hai phiên bản trên cùng embedding, và báo cáo riêng AP chẩn đoán. Không áp dụng chứng minh trên cho AP@200 của nhóm.

## 7. Đã kiểm tra được gì?

- Mã chạy trên CPU với PyTorch 2.8.0. Phản ví dụ cho $G(A)=G(B)=0$, $G(AB)=E_{AB}=1/6$.
- Kiểm tra 2.800 giá trị AP theo nhóm bằng cách tính trực tiếp từ danh sách xếp hạng. Đối chiếu thêm 150 giá trị đối chứng với liệt kê mọi hoán vị, cả đếm cứng và làm trơn. Gradient đã được kiểm tra khi cố định trọng số chọn cặp đúng như stop-gradient. Hai phép kiểm tra AP và gradient có trong chương trình khi chạy không đối số. Kiểm tra liệt kê hoán vị được chạy riêng.
- Trong thử nghiệm kỹ thuật 300 episode trên embedding Gaussian có tâm lớp, chênh lệch G khi chọn theo điểm chung và theo tổng riêng lần lượt là 0,03346 và 0,03255. Với chọn theo E, trung bình E trên mẫu khác là −0,00079 so với −0,00064 khi chọn ngẫu nhiên. Mô phỏng này chưa cho tín hiệu E tái lập. Nó dùng NumPy default_rng(45), sinh trước hai ma trận nhiễu chuẩn cho phép thử không tâm, sau đó lần lượt sinh nhiễu sketch, nhiễu ảnh, tâm lớp ảnh và nhiễu lệch tâm. Pilot dùng seed 7. Phép thử dùng 14 lớp, 50 mẫu mỗi miền mỗi lớp, 32 chiều, nhiễu chuẩn đơn vị, tâm sketch lệch tâm ảnh bằng nhiễu chuẩn nhân 0,8. Đây là một lần kiểm tra kỹ thuật, không có cấu trúc tương tác được cài sẵn.
- Chưa có ảnh hoặc embedding thật để chạy pilot. Không có kết quả cho thấy phương pháp vượt SG-SPL. Đề xuất hiện ở mức giả thuyết và mã thử nghiệm.

