# Tr?ng th?i Lab 2

- Ho?n th?nh data/model/training/evaluation v? E1?E5 CPU, m?i l??t 1 epoch.
- Ho?n th?nh VGG16 v? DenseNet121 tr?n Colab Tesla T4, m?i model 10 epoch.
- DenseNet121 epoch 4: validation 94.16%, test 93.87%, weighted F1 0.938689.
- Notebook t?ng h?p: notebooks/00_lab2_presentation_flow.ipynb; notebook training GPU: notebooks/Lab2_Colab_10epochs.ipynb.
- TensorBoard c?p nh?t: ch?y python src/export_lab2_tensorboard.py, r?i python -m tensorboard.main --logdir outputs/tensorboard_current --port 6006.
- Log c?p nh?t l? b?n t?i xu?t history th?c ?o; Colab history tr?ch stdout, test metrics t? b?ng output ?? l?m tr?n.
- Ch?a t?i predictions t?ng ?nh, event logs v? checkpoint Colab g?c t? Drive. C? ?nh confusion matrix output.
- E5_finetuning CPU c? ch?a ho?n th?nh; M1/M2 ch?a ch?y, kh?ng t?nh v?o k?t qu?.
- Kh?ng c?n train th?m ?? ho?n th?nh y?u c?u ch?nh. C?n artifact g?c ?? ho?n thi?n b?n giao v? ph?n t?ch l?i theo l?p.
