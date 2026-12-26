<div align="center">

# Face Recognition with YuNet and SFace

### Enroll, train and recognize with lightweight ONNX models

**Phan Van Hoang Anh**

<p>
<img src="https://img.shields.io/badge/Python-3-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python: 3">
<img src="https://img.shields.io/badge/OpenCV-vision-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV: vision">
<img src="https://img.shields.io/badge/Runtime-ONNX-005CED?style=flat-square&logo=onnx&logoColor=white" alt="Runtime: ONNX">
<img src="https://img.shields.io/badge/Classifier-linear%20SVM-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="Classifier: linear SVM">
</p>

</div>

---

## TL;DR

A compact recognition pipeline that needs no deep learning framework and no network training. Pretrained models extract a face embedding, and a linear classifier learns new people from their enrolled images.

## Method

```mermaid
flowchart LR
  A[Camera] --> B[YuNet<br/>face detection]
  B --> C[Align and crop]
  C --> D[SFace<br/>128-D embedding]
  D --> E[Linear SVM]
  E --> F[Identity]
```

## Quick start

```bash
git clone https://github.com/hoanganhidi0822/Face-Recognition.git
cd Face-Recognition/Face_Recognition
pip install opencv-python numpy scikit-learn joblib matplotlib
```

| Step | Command | Result |
|---|---|---|
| 1. Enroll | `cd Buoc1 && python get_face1.py` | Face crops saved by name |
| 2. Train | `cd Buoc2 && python Training.py` | `model/svc.pkl` |
| 3. Recognize | `cd Buoc3 && python predict.py` | Live identification |

Run each script from its own folder, because the paths are relative. After enrolling new people, update the name list `mydict` in `predict.py` in the same alphabetical order as the image folders.

## Limitations

- The classifier always returns a known identity. Add a similarity threshold to reject strangers.
- There is no liveness detection, so a photograph can deceive the system. Do not use it for access control.
- Training on heavily unbalanced classes gives misleading accuracy.

> [!IMPORTANT]
> Face images are biometric data. Obtain consent before enrolling anyone, and do not publish their images.

## References

- W. Wu et al., "YuNet: A Tiny Millisecond-level Face Detector," *Machine Intelligence Research*, 2023.
- Y. Zhong et al., "SFace: Sigmoid-Constrained Hypersphere Loss for Robust Face Recognition," *IEEE Transactions on Image Processing*, 2021.

Models come from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo).

---

<div align="center"><sub>Maintained by <a href="https://github.com/hoanganhidi0822">Phan Van Hoang Anh</a> · Questions and bug reports are welcome in Issues.</sub></div>
