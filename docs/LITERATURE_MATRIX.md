# Literature Matrix - CWT + CNN/Transfer Learning

Mục tiêu: dùng matrix này để viết related work và quyết định protocol, không chỉ liệt kê citation. Các con số accuracy dưới đây phải được đọc cùng protocol split của từng bài; không dùng chúng làm benchmark tuyệt đối cho đồ án.

| ID | Nguồn / link | Dữ liệu & phương pháp | Kết quả/insight đã xác nhận | Ứng dụng cho đề tài |
|---|---|---|---|---|
| L01 | [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter) | Benchmark rung vòng bi; có Normal, IR, OR, Ball; nhiều tốc độ, tải, vị trí sensor và fault size. | CWRU là nguồn raw data chính của nhóm. Cần lập data card theo file/RPM/sensor, không suy luận metadata chỉ từ label. | Dùng kênh DE làm experiment chính; manifest phải giữ RPM, sensor, fault location và fault size. |
| L02 | Mallat (1999), *A Wavelet Tour of Signal Processing*, 2nd ed. | Cơ sở lý thuyết time-frequency và wavelet. | CWT biểu diễn đồng thời thời gian-tần số; lựa chọn wavelet/scales là hyperparameter cần được kiểm soát. | Cơ sở lý thuyết cho phần CWT; thử `morl`, `mexh`, `cmor1.5-1.0` trong ablation. |
| L03 | Pan & Yang (2010), [A Survey on Transfer Learning](https://doi.org/10.1109/TKDE.2009.191), IEEE TKDE. | Survey về transfer learning và domain mismatch. | Transfer learning hữu ích khi dữ liệu đích hạn chế nhưng có nguy cơ mismatch giữa source (ImageNet) và scalogram. | Freeze backbone trước, sau đó unfreeze có kiểm soát; so sánh với CNN from-scratch. |
| L04 | Khan et al. (2021), [Bearing Fault Detection Using Scalogram and Switchable Normalization-Based CNN](https://doi.org/10.1109/ACCESS.2021.3089698), IEEE Access. | CWT scalogram + CNN có Switchable Normalization trên CWRU; so sánh với batch normalization và spectrogram. | Báo cáo test accuracy 99.44-100% theo nhiều batch size/dataset. | Paper CWT→ảnh→CNN trực tiếp nhất để tham khảo baseline CNN và normalization; không sao chép accuracy nếu split khác. |
| L05 | Xu et al. (2021), [A hybrid deep-learning model for fault diagnosis of rolling bearings](https://www.sciencedirect.com/science/article/pii/S0263224120310307), *Measurement*. | CWT chuyển tín hiệu sang grayscale image; CNN trích đặc trưng, gcForest phân loại; case study CWRU và XJTU-SY. | Dùng confusion matrix đa lớp để phân tích lỗi; có kiểm chứng trên hơn một dataset. | Làm related work về hybrid CWT-CNN; nhóm chỉ cần CNN/TL đơn giản hơn để giữ phạm vi khả thi. |
| L06 | Hendriks, Dumond & Knox (2022), [Towards better benchmarking using the CWRU bearing fault dataset](https://doi.org/10.1016/j.ymssp.2021.108732), *MSSP*. | Benchmark CNN trên CWRU trong bối cảnh domain shift. | Chỉ ra protocol phổ biến có thể để cùng physical bearing xuất hiện ở train/test, làm giảm ý nghĩa generalization; đề xuất split độc lập hơn. | Căn cứ bắt buộc: split source file trước sliding window; report rõ split unit và seed. |
| L07 | Wu et al. (2023), [Signal-to-Image: Rolling Bearing Fault Diagnosis Using ResNet Family Deep-Learning Models](https://ira.lib.polyu.edu.hk/bitstream/10397/108669/1/processes-11-01527.pdf), *Processes*, 11, 1527. | CWT signal-to-image trên CWRU rồi dùng các model ResNet family. | Xác nhận ResNet là backbone phù hợp cho scalogram khi ảnh biểu diễn đặc trưng time-frequency. | ResNet18 là model transfer-learning chính; ResNet50 chỉ chạy nếu tài nguyên và timeline cho phép. |
| L08 | Lv et al. (2026), [CWT-EfficientNet: Continuous Wavelet Transform Time-Frequency Analysis with Transfer Learning for Interpretable Bearing Fault Diagnosis](https://doi.org/10.1109/AIITA69518.2026.11567303), AIITA 2026. | CWT scalogram + EfficientNet-B0 pretrained + augmentation + Grad-CAM++; CWRU 10 classes. | Báo cáo 97.50% accuracy; ablation cho thấy CWT, transfer learning và augmentation đều đóng góp. | EfficientNet-B0 là model so sánh trực tiếp với ResNet18; Grad-CAM++ là phần mở rộng nếu dư thời gian. |
| L09 | Wang & Wang (2025), [Bearing Fault Diagnosis Method Based on Long Term, CWT and Multi-Scale Bilinear Res2Net](https://doi.org/10.3233/ATDE250694). | CWT image, ResNet-34/DenseNet-121 và attention modules; đánh giá điều kiện tải/nhiễu. | Báo cáo 96.82% average accuracy ở variable-load experiment; dùng ảnh 224×224. | Hỗ trợ lựa chọn window 2048 và ảnh 224×224; attention/Res2Net nằm ngoài phạm vi MVP. |
| L10 | [CWT-PAA-ResNet](https://www.mdpi.com/2079-9292/15/4/899) (2026), *Electronics*. | CWT tạo ảnh time-frequency, ResNet18 và parallel axial attention; CWRU và kiểm chứng cross-dataset. | Báo cáo >99.67% trong nhiều operating regimes và >95% ở noise SNR −4 đến 4 dB. | Tham khảo robustness/noise experiment; cần đọc kỹ thứ tự windowing/split trước khi đối chiếu result. |

## Kết luận thiết kế rút ra

1. **MVP:** `DE signal → window 2048 → CWT 224×224 RGB → ResNet18 pretrained → 4-class classification`.
2. **Model so sánh:** CNN from-scratch trên scalogram và EfficientNet-B0 pretrained.
3. **Ablation tối thiểu:** 3 mother wavelets với cùng file split/model nhỏ; sau đó chỉ dùng wavelet tốt nhất cho training cuối.
4. **Protocol bắt buộc:** chia theo source file trước windowing; log seed/config và công bố cả macro-F1, confusion matrix, learning curves.
5. **Không làm MVP:** attention module, Res2Net, multi-sensor fusion hay Grad-CAM++; chỉ thực hiện khi phần bắt buộc đã hoàn thành.

## Đối chiếu với hệ đã triển khai

Phần "Kết luận thiết kế" ở trên là kế hoạch tuần 1. Khi triển khai, một số điểm đã đổi:

| Kế hoạch | Thực tế (xem `docs/BAO_CAO_KET_QUA.md`) |
|---|---|
| Chia theo source file trước windowing | Chia theo **vòng bi** (69 nhóm, 5 fold), chặt hơn vì cùng một vòng bi không nằm ở cả train và test |
| L03: freeze backbone rồi unfreeze dần | Fine-tune toàn bộ ngay từ đầu với 2 learning rate (1e-4 backbone, 1e-3 CBAM + đầu); so với from-scratch bằng ablation B2 (không pretrained) |
| Ablation 3 wavelet trước, rồi dùng wavelet tốt nhất | Dùng morl từ đầu; ablation mexh / cmor / STFT / CNN 1D làm sau HUST, chỉ để báo cáo: mexh kém hơn, cmor chưa thấy khác, STFT tốt hơn morl ở SNR thấp (BAO_CAO mục 12). Hệ cuối giữ morl |
| Chỉ CWRU, kênh DE | 4 bộ CWRU + MFPT + PU + Ottawa trong miền, HUST làm máy khác |
| Không attention trong MVP | Có GatedCBAM (cổng γ khởi tạo 0); ablation B1 cho thấy không có tác dụng đo được |

## Việc đọc sâu còn lại của Khải

- Đọc full text L04, L06, L07, L08 trước để viết Chương 2 và phần protocol.
- Bổ sung cho mỗi bài: số lớp, split unit, train/test ratio, window length, wavelet/scales, image size, metrics, baseline và limitation.
- Kiểm chứng lại DOI/metadata trước khi trích dẫn chính thức trong báo cáo.
