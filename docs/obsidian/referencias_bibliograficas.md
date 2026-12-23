# Referências Bibliográficas Consolidadas — CardioPredict (Catálogo Mestre)

Este documento reúne **100% das referências bibliográficas** utilizadas em todo o repositório **CardioPredict Server** (código-fonte em `src/` e base de conhecimento em `docs/obsidian/`), separadas de forma estruturada entre:
1. **Livros-texto consolidados e diretrizes clínicas abertas** — espinha dorsal da **Cardiologia / Eletrocardiografia**, **Processamento Digital de Sinais** e **Aprendizado de Máquina**;
2. **Artigos primários e diretrizes técnicas** — fontes originais insubstituíveis para datasets específicos, Ontologia v4, qualidade e filtragem de sinal, arquiteturas 1D (2016–2024), treinamento, equidade/viés e XAI.

---

## 1. Cardiologia, Eletrofisiologia e Eletrocardiografia (Tratados e Diretrizes Abertas)

Toda a base clínica do projeto — fisiologia das ondas P-QRS-T, derivações de Einthoven, territórios anatômicos das 12 derivações, critérios diagnósticos de hipertrofias, bloqueios de condução, arritmias, isquemia/infarto e diagnósticos diferenciais — apoia-se nos seguintes tratados e diretrizes clínicas de acesso aberto:

| Tema Clínico no CardioPredict | Módulos Relacionados | Obras e Diretrizes de Referência |
| :--- | :--- | :--- |
| **Eletrofisiologia cardíaca, potencial de ação, Lei de Einthoven, projeções vetoriais (VCG) e derivações** | `processing/signal.py`, `processing/augmentation.py`, `anatomia_12_derivacoes_clinica.md` | **Guyton & Hall** — *Tratado de Fisiologia Médica* (GEN / Guanabara Koogan / Elsevier)<br>**Malmivuo & Plonsey (1995)** — *Bioelectromagnetism* (Oxford University Press — acesso aberto oficial em `bem.fi/book/`) |
| **Tratado geral de cardiologia clínica** (síndromes coronarianas, arritmias, distúrbios de condução, insuficiência cardíaca e eletrocardiografia clínica) | `core/constants.py`, `processing/ontology/`, `xai/faithfulness.py` | **Braunwald** (Zipes, Libby, Bonow, Mann, Tomaselli) — *Tratado de Doenças Cardiovasculares* (11ª ed., 2 vols., GEN / Guanabara Koogan, 2022) |
| **Interpretação sistemática do ECG normal e patológico** (intervalos `PR`, `QRS`, `QT/QTc`, sobrecargas cavitárias `LVH`/`RVH`/`LAE`, bloqueios de ramo/fasciculares, BAVs e arritmias) | `processing/measurements.py`, `processing/ontology/`, `limites_fisiologicos_medicoes.md` | **Samesima et al. (2022)** — *Diretriz da SBC sobre a Análise e Emissão de Laudos Eletrocardiográficos – 2022* (*Arq. Bras. Cardiol.*, acesso aberto em português — SciELO) |
| **Diagnóstico diferencial no ECG e territórios coronarianos** (exclusão de supra-ST não isquêmico — pericardite e repolarização precoce — vs. infarto agudo, critérios de voltagem vs. `LVH`, bloqueios, baixa voltagem `LVOLT`) | `processing/ontology/rules_mimic.py`, `processing/ontology/rules_ptbxl.py`, `processing/reports.py` | **Samesima et al. (2022)** — *Diretriz da SBC de Eletrocardiografia – 2022* (*Arq. Bras. Cardiol.*, acesso aberto)<br>**Thygesen et al. (2018/2019)** — *Fourth Universal Definition of Myocardial Infarction* (*Eur. Heart J.* / *Circulation*, acesso aberto) |

### Referências Completas (Cardiologia — Tratados e Diretrizes Abertas)
1. **GUYTON, A. C.; HALL, J. E.** *Tratado de Fisiologia Médica.* Rio de Janeiro: Grupo GEN / Guanabara Koogan (Elsevier).
2. **MALMIVUO, J.; PLONSEY, R.** *Bioelectromagnetism: Principles and Applications of Bioelectric and Biomagnetic Fields.* New York: Oxford University Press, 1995. Acesso aberto oficial: `https://www.bem.fi/book/`.
3. **SAMESIMA, N.; GOD, E. G.; KRUSE, J. C. L.; LEAL, M. G.; PINHO, C.; FRANÇA, F. F. A. C.; et al.** *Diretriz da Sociedade Brasileira de Cardiologia sobre a Análise e Emissão de Laudos Eletrocardiográficos – 2022.* Arquivos Brasileiros de Cardiologia, 119(4), pp. 638–680, 2022. DOI: `10.36660/abc.20220623` (Acesso aberto — SciELO).
4. **THYGESEN, K.; ALPERT, J. S.; JAFFE, A. S.; et al.** *Fourth Universal Definition of Myocardial Infarction (2018).* European Heart Journal, 40(3), pp. 237–269, 2019 (DOI: `10.1093/eurheartj/ehy462`) / Circulation, 138(20), pp. e618–e651, 2018 (DOI: `10.1161/CIR.0000000000000617`) (Acesso aberto).
5. **ZIPES, D. P.; LIBBY, P.; BONOW, R. O.; MANN, D. L.; TOMASELLI, G. F. (Orgs.).** *Braunwald: Tratado de Doenças Cardiovasculares.* 11ª ed., 2 vols. Rio de Janeiro: Grupo GEN / Guanabara Koogan, 2022. ISBN: `978-85-9515-853-5`.

---

## 2. Processamento Digital de Sinais e Aprendizado de Máquina (Livros-Texto Consolidados)

| Tema de Engenharia no CardioPredict | Módulos Relacionados | Livros-Texto de Referência |
| :--- | :--- | :--- |
| **Amostragem (Nyquist), filtros IIR Butterworth, filtros FIR (janela de Hann), resposta em fase e sistemas multitaxa / reamostragem polifásica** | `processing/signal.py`, `processing/augmentation.py`, `decisoes_processamento_sinal.md` | **Diniz, Silva & Netto (2014)** — *Processamento Digital de Sinais: Projeto e Análise de Sistemas* (2ª ed., Bookman)<br>**Oppenheim & Schafer (2013)** — *Processamento em Tempo Discreto de Sinais* (3ª ed., Pearson) |
| **Fundamentos de Machine Learning, validação sem data leakage, métricas em classes desbalanceadas (ROC-AUC, F1, PR-AUC) e MLPs** | `models/mlp.py`, `models/evaluation/`, `data/split.py`, `decisoes_metricas_clinicas.md` | **Hastie, Tibshirani & Friedman (2009)** — *The Elements of Statistical Learning* (2ª ed., Springer — PDF oficial gratuito em Stanford)<br>**Haykin (2001)** — *Redes Neurais: Princípios e Prática* (2ª ed., Bookman)<br>**Saito & Rehmsmeier (2015)** — *PLOS ONE* (acesso aberto, Seção 7) |

### Referências Completas (PDS e IA — Livros-Texto)
6. **DINIZ, P. S. R.; SILVA, E. A. B.; NETTO, S. L.** *Processamento Digital de Sinais: Projeto e Análise de Sistemas.* 2ª ed. Porto Alegre: Bookman, 2014.
7. **HASTIE, T.; TIBSHIRANI, R.; FRIEDMAN, J.** *The Elements of Statistical Learning: Data Mining, Inference, and Prediction.* 2nd ed. New York: Springer, 2009. ISBN: `978-0-387-84857-0`. Acesso aberto oficial: `https://web.stanford.edu/~hastie/ElemStatLearn/`.
8. **HAYKIN, S.** *Redes Neurais: Princípios e Prática.* 2ª ed. Porto Alegre: Bookman, 2001. ISBN: `978-85-7307-718-6`.
9. **OPPENHEIM, A. V.; SCHAFER, R. W.** *Processamento em Tempo Discreto de Sinais.* 3ª ed. São Paulo: Pearson Education do Brasil, 2013. ISBN: `978-85-8143-102-4`.

---

## 3. Bases de Dados, Ontologia v4, Harmonização e Incerteza (`U-Ignore`)

10. **Gow, B., Pollard, T., Nathanson, L. A., Johnson, A., Moody, B., Fernandes, C., Greenbaum, N., Berkowitz, S., Moukheiber, D., Eslami, P., Carbonati, T., Chaudhari, A., Herbst, E., Mark, R., & Horng, S. (2023).** *MIMIC-IV-ECG: Diagnostic Electrocardiogram Matched Subset (version 1.0).* PhysioNet. DOI: `10.13026/4nqg-sb35`.
11. **Irvin, J., Rajpurkar, P., Ko, M., Yu, Y., Ciurea-Ilcus, S., Chute, C., Marklund, H., Haghgoo, B., Ball, R., Shpanskaya, K., Seekins, J., Mong, D. A., Halabi, S. S., Sandberg, J. K., Jones, R., Larson, D. B., Langlotz, C. P., Patel, B. N., Lungren, M. P., & Ng, A. Y. (2019).** *CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison.* Proceedings of the AAAI Conference on Artificial Intelligence, 33(01), pp. 590–597.
12. **Perez Alday, E. A., Gu, A., Shah, A. J., Robichaux, C., Wong, A.-K. I., Liu, C., Liu, F., Rad, A. B., Elola, A., Seyedi, S., Li, Q., Sharma, A., Clifford, G. D., & Reyna, M. A. (2020/2021).** *Classification of 12-lead ECGs: The PhysioNet/Computing in Cardiology Challenge 2020.* Physiological Measurement, 41(12), 124003. DOI: `10.1088/1361-6579/abc960`.
13. **Reyna, M. A., Sadr, N., Perez Alday, E. A., Gu, A., Shah, A. J., Robichaux, C., Rad, A. B., Elola, A., Seyedi, S., Ansari, S., Ghanbari, H., Li, Q., Sharma, A., & Clifford, G. D. (2022).** *Issues in the automated classification of multilead ECGs using heterogeneous labels and populations.* Physiological Measurement, 43(8), 084001.
14. **Strodthoff, N., Wagner, P., Schaeffter, T., & Samek, W. (2021).** *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL.* IEEE Journal of Biomedical and Health Informatics, 25(5), pp. 1519–1528.
15. **Strodthoff, N., Mehari, T., Nagel, C., Aston, P. J., Sundar, A., Graff, C., Kanters, J. K., Haverkamp, W., Dössel, O., Baer, M., Oeff, M., & Wagner, P. (2023).** *PTB-XL+, a comprehensive electrocardiographic feature dataset.* Scientific Data, 10, 279. DOI: `10.1038/s41597-023-02153-8`.
16. **Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020).** *PTB-XL, a large publicly available electrocardiography dataset.* Scientific Data, 7, 154. DOI: `10.1038/s41597-020-0495-6`.

---

## 4. Processamento de Biossinais, Qualidade de Sinal e Medições Fisiológicas

17. **Butterworth, S. (1930).** *On the Theory of Filter Amplifiers.* Experimental Wireless & the Wireless Engineer, 7, pp. 536–541.
18. **Clifford, G. D., Behar, J., Li, Q., & Rezek, I. (2012).** *Signal quality indices and data fusion for determining clinical acceptability of electrocardiograms.* Physiological Measurement, 33(9), pp. 1419–1433. DOI: `10.1088/0967-3334/33/9/1419`.
19. **Fridericia, L. S. (1920).** *Die Systolendauer im Elektrokardiogramm bei normalen Menschen und bei Herzkranken.* Acta Medica Scandinavica, 53, pp. 469–486.
20. **Goldberger, A. L., Amaral, L. A. N., Glass, L., Hausdorff, J. M., Ivanov, P. C., Mark, R. G., Mietus, J. E., Moody, G. B., Peng, C.-K., & Stanley, H. E. (2000).** *PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals.* Circulation, 101(23), pp. e215–e220.
21. **Gustafsson, F. (1996).** *Determining the initial states in forward-backward filtering.* IEEE Transactions on Signal Processing, 44(4), pp. 988–992.
22. **Hancock, E. W., Deal, B. J., Mirvis, D. M., Okin, P., Kligfield, P., & Gettes, L. S. (2009).** *AHA/ACCF/HRS Recommendations for the Standardization and Interpretation of the Electrocardiogram: Part V: Electrocardiogram Changes Associated With Cardiac Chamber Hypertrophy.* Circulation, 119(10), pp. e251–e261 (*JACC*, 53(11), pp. 992–1002).
23. **Kligfield, P., Gettes, L. S., Bailey, J. J., et al. (2007).** *Recommendations for the Standardization and Interpretation of the Electrocardiogram: Part I: The Electrocardiogram and Its Technology.* Circulation, 115(10), pp. 1306–1324. DOI: `10.1161/CIRCULATIONAHA.106.180200`.
24. **Levkov, C., Mihov, G., Ivanov, R., Daskalov, I., Christov, I., & Dotsinsky, I. (2005).** *Subtraction of 50 Hz interference from the electrocardiogram.* BioMedical Engineering OnLine, 4, 29.
25. **Mason, J. W., Hancock, E. W., Gettes, L. S., et al. (2007).** *Recommendations for the Standardization and Interpretation of the Electrocardiogram: Part II: The Electrocardiography Diagnostic Statement List.* Circulation, 115(10), pp. 1325–1332 (*JACC*, 49(10), pp. 1128–1135).
26. **Mason, J. W., Ramseth, D. J., Chanter, D. O., Moon, T. E., Goodman, D. B., & Mendzelevski, B. (2007).** *Electrocardiographic reference ranges derived from 79,743 ambulatory subjects.* Journal of Electrocardiology, 40(3), pp. 228–234.
27. **Rautaharju, P. M., Surawicz, B., Gettes, L. S., et al. (2009).** *AHA/ACCF/HRS Recommendations for the Standardization and Interpretation of the Electrocardiogram: Part IV: The ST Segment, T and U Waves, and the QT Interval.* Circulation, 119(10), pp. e241–e250 (*JACC*, 53(11), pp. 982–991).
28. **Sagie, A., Larson, M. G., Goldberg, R. J., Bengtson, J. R., & Levy, D. (1992).** *An improved method for adjusting the QT interval for heart rate (the Framingham Heart Study).* American Journal of Cardiology, 70(7), pp. 797–801.
29. **Surawicz, B., Childers, R., Deal, B. J., Gettes, L. S., et al. (2009).** *AHA/ACCF/HRS Recommendations for the Standardization and Interpretation of the Electrocardiogram: Part III: Intraventricular Conduction Disturbances.* Circulation, 119(10), pp. e235–e240 (*JACC*, 53(11), pp. 976–981).
30. **Wagner, G. S., Macfarlane, P., Wellens, H., Josephson, M., Gorgels, A., Mirvis, D. M., Pahlm, O., Surawicz, B., Kligfield, P., Childers, R., & Gettes, L. S. (2009).** *AHA/ACCF/HRS Recommendations for the Standardization and Interpretation of the Electrocardiogram: Part VI: Acute Ischemia/Infarction.* Circulation, 119(10), pp. e262–e270 (*JACC*, 53(11), pp. 1003–1011).

---

## 5. Data Augmentation Fisiológico para ECG

31. **Gopal, B., Han, R., Raghupathi, G., Ng, A. Y., Tison, G. H., & Rajpurkar, P. (2021).** *3KG: Contrastive Learning of 12-Lead Electrocardiograms using Physiologically-Inspired Augmentations.* Proceedings of Machine Learning for Health (ML4H), PMLR 158, pp. 156–167.
32. **Mehari, T., & Strodthoff, N. (2022).** *Self-supervised representation learning from 12-lead ECG data.* Computers in Biology and Medicine, 141, 105114. DOI: `10.1016/j.compbiomed.2021.105114`.
33. **Nonaka, N., & Seita, J. (2020/2021).** *Data Augmentation for Electrocardiogram Classification with Deep Neural Network / RandECG.* Annual Conference of the Japanese Society for Artificial Intelligence (JSAI 2021), arXiv:2009.04398.

---

## 6. Arquiteturas Profundas 1D e Componentes Estruturais

34. **Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016).** *Layer Normalization.* arXiv preprint arXiv:1607.06450.
35. **Chen, T., Xu, B., Zhang, C., & Guestrin, C. (2016).** *Training Deep Nets with Sublinear Memory Cost.* arXiv preprint arXiv:1604.06174.
36. **Dao, T., & Gu, A. (2024).** *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality.* Proceedings of the 41st International Conference on Machine Learning (ICML 2024).
37. **Elfwing, S., Uchibe, E., & Doya, K. (2018).** *Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning.* Neural Networks, 107, pp. 3–11.
38. **Gu, A., & Dao, T. (2024).** *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* First Conference on Language Modeling (COLM 2024), arXiv:2312.00752.
39. **Hannun, A. Y., Rajpurkar, P., Haghpanahi, M., Tison, G. H., Bourn, C., Turakhia, M. P., & Ng, A. Y. (2019).** *Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network.* Nature Medicine, 25(1), pp. 65–69.
40. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** *Deep Residual Learning for Image Recognition.* Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 770–778.
41. **Hendrycks, D., & Gimpel, K. (2016).** *Gaussian Error Linear Units (GELUs).* arXiv preprint arXiv:1606.08415.
42. **Howard, J., & Gugger, S. (2020).** *Fastai: A Layered API for Deep Learning.* Information, 11(2), 108.
43. **Hu, J., Shen, L., & Sun, G. (2018).** *Squeeze-and-Excitation Networks.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 7132–7141.
44. **Ioffe, S., & Szegedy, C. (2015).** *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.* Proceedings of the 32nd International Conference on Machine Learning (ICML), pp. 448–456.
45. **Mehari, T., & Strodthoff, N. (2023).** *Towards quantitative precision for ECG analysis: Leveraging state space models, self-supervision and patient metadata.* IEEE Journal of Biomedical and Health Informatics, 27(11), pp. 5326–5334.
46. **Natarajan, A., Chang, Y., Mariani, S., Rahman, A., Boverman, G., Vij, S., & Rubin, J. (2020).** *A Wide and Deep Transformer Neural Network for 12-Lead ECG Classification.* Computing in Cardiology (CinC), vol. 47.
47. **Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023).** *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers.* International Conference on Learning Representations (ICLR 2023).
48. **Qiang, Y., Dong, X., Liu, X., Yang, Y., Hu, F., & Wang, R. (2024).** *ECGMamba: Towards Efficient ECG Classification with BiSSM.* IEEE International Conference on Bioinformatics and Biomedicine (BIBM 2024), arXiv:2406.10098.
49. **Ribeiro, A. H., Ribeiro, M. H., Paixão, G. M. M., Oliveira, D. M., Gomes, P. R., Canazart, J. A., Ferreira, M. P. S., Andersson, C. R., Macfarlane, P. W., Meira Jr., W., Schön, T. B., & Ribeiro, A. L. P. (2020).** *Automatic diagnosis of the 12-lead ECG using a deep neural network.* Nature Communications, 11, 1760. DOI: `10.1038/s41467-020-15432-4`.
50. **Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014).** *Dropout: A Simple Way to Prevent Neural Networks from Overfitting.* Journal of Machine Learning Research, 15(56), pp. 1929–1958.
51. **Tishby, N., & Zaslavsky, N. (2015).** *Deep Learning and the Information Bottleneck Principle.* IEEE Information Theory Workshop (ITW), pp. 1–5.
52. **Zhang, B., & Sennrich, R. (2019).** *Root Mean Square Layer Normalization.* Advances in Neural Information Processing Systems (NeurIPS 2019), 32.
53. **Zhu, L., Liao, B., Zhang, Q., Wang, X., Liu, W., & Wang, X. (2024).** *Vision Mamba: Efficient Visual Representation Learning with Bidirectional State Space Model.* Proceedings of the 41st International Conference on Machine Learning (ICML 2024).
54. **Zhu, Z., Wang, H., Zhao, T., Guo, Y., Xu, Z., Liu, Z., Liu, S., Lan, X., Sun, X., & Feng, M. (2020).** *Classification of Cardiac Abnormalities From ECG Signals Using SE-ResNet.* Computing in Cardiology (CinC), vol. 47.

---

## 7. Treinamento, Otimização Bayesiana, Calibração e Métricas

55. **Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019).** *Optuna: A Next-generation Hyperparameter Optimization Framework.* Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD), pp. 2623–2631.
56. **Cui, Y., Jia, M., Lin, T.-Y., Song, Y., & Belongie, S. (2019).** *Class-Balanced Loss Based on Effective Number of Samples.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 9260–9269.
57. **Goyal, P., Dollár, P., Girshick, R., Noordhuis, P., Wesolowski, L., Kyrola, A., Tulloch, A., Jia, Y., & He, K. (2017).** *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour.* arXiv preprint arXiv:1706.02677.
58. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** *On Calibration of Modern Neural Networks.* Proceedings of the 34th International Conference on Machine Learning (ICML 2017), PMLR 70, pp. 1321–1330.
59. **Kalamkar, D., Mudigere, D., Mellempudi, N., et al. (2019).** *A Study of BFLOAT16 for Deep Learning Training.* arXiv preprint arXiv:1905.12322.
60. **Lipton, Z. C., Elkan, C., & Naryanaswamy, B. (2014).** *Optimal Thresholding of Classifiers to Maximize F1 Measure.* European Conference on Machine Learning and Principles and Practice of Knowledge Discovery in Databases (ECML-PKDD 2014), pp. 225–239.
61. **Loshchilov, I., & Hutter, F. (2017).** *SGDR: Stochastic Gradient Descent with Warm Restarts.* International Conference on Learning Representations (ICLR 2017).
62. **Loshchilov, I., & Hutter, F. (2019).** *Decoupled Weight Decay Regularization.* International Conference on Learning Representations (ICLR 2019).
63. **Micikevicius, P., Narang, S., Alben, J., et al. (2018).** *Mixed Precision Training.* International Conference on Learning Representations (ICLR 2018).
64. **Pascanu, R., Mikolov, T., & Bengio, Y. (2013).** *On the Difficulty of Training Recurrent Neural Networks.* Proceedings of the 30th International Conference on Machine Learning (ICML 2013), pp. 1310–1318.
65. **Prechelt, L. (1998).** *Early Stopping — But When?* Neural Networks: Tricks of the Trade, Lecture Notes in Computer Science, vol. 1524, pp. 55–69.
66. **Saito, T., & Rehmsmeier, M. (2015).** *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.* PLOS ONE, 10(3), e0118432. DOI: `10.1371/journal.pone.0118432` (Acesso aberto).
67. **Shallue, C. J., Lee, J., Antognini, J., Sohl-Dickstein, J., Frostig, R., & Dahl, G. E. (2019).** *Measuring the Effects of Data Parallelism on Neural Network Training.* Journal of Machine Learning Research (JMLR), 20(112), pp. 1–49.

---

## 8. Auditoria de Viés, Equidade Demográfica e Generalização Externa

68. **Attia, Z. I., Friedman, P. A., Noseworthy, P. A., Lopez-Jimenez, F., Ladewig, D. J., Satam, G., Pellikka, P. A., Munger, T. M., Asirvatham, S. J., Scott, C. G., Carter, R. E., & Kapa, S. (2019).** *Age and Sex Estimation Using Artificial Intelligence From Standard 12-Lead ECGs.* Circulation: Arrhythmia and Electrophysiology, 12(9), e007284.
69. **Collins, G. S., Moons, K. G. M., Dhiman, P., et al. (2024).** *TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods.* BMJ, 385, e078378.
70. **Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. (2020).** *Shortcut Learning in Deep Neural Networks.* Nature Machine Intelligence, 2(11), pp. 665–673.
71. **Hanley, J. A., & McNeil, B. J. (1982).** *The Meaning and Use of the Area under a Receiver Operating Characteristic (ROC) Curve.* Radiology, 143(1), pp. 29–36.
72. **Noseworthy, P. A., Attia, Z. I., Brewer, L. C., Hayes, S. N., Yao, X., Kapa, S., Friedman, P. A., & Lopez-Jimenez, F. (2020).** *Assessing and Mitigating Bias in Medical Artificial Intelligence: The Effects of Race and Ethnicity on a Deep Learning Model for ECG Analysis.* Circulation: Arrhythmia and Electrophysiology, 13(3), e007988.
73. **Ransohoff, D. F., & Feinstein, A. R. (1978).** *Problems of Spectrum and Bias in Evaluating the Efficacy of Diagnostic Tests.* New England Journal of Medicine, 299(17), pp. 926–930.
74. **Seyyed-Kalantari, L., Zhang, H., McDermott, M. B. A., Chen, I. Y., & Ghassemi, M. (2021).** *Underdiagnosis bias of artificial intelligence algorithms applied to chest radiographs in under-served patient populations.* Nature Medicine, 27(12), pp. 2176–2182.
75. **Zech, J. R., Badgeley, M. A., Liu, M., Costa, A. B., Titano, J. J., & Oermann, E. K. (2018).** *Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study.* PLOS Medicine, 15(11), e1002683.

---

## 9. Explicabilidade Clínica (XAI) e Validação de Fidelidade

76. **Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., & Kim, B. (2018).** *Sanity Checks for Saliency Maps.* Advances in Neural Information Processing Systems (NeurIPS 2018), 31.
77. **Petsiuk, V., Das, A., & Saenko, K. (2018).** *RISE: Randomized Input Sampling for Explanation of Black-box Models.* British Machine Vision Conference (BMVC 2018).
78. **Samek, W., Binder, A., Montavon, G., Lapuschkin, S., & Müller, K.-R. (2017).** *Evaluating the Visualization of What a Deep Neural Network Has Learned.* IEEE Transactions on Neural Networks and Learning Systems (TNNLS), 28(11), pp. 2660–2673. DOI: `10.1109/TNNLS.2016.2599820`.
79. **Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017).** *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* Proceedings of the IEEE International Conference on Computer Vision (ICCV 2017), pp. 618–626.
80. **Sundararajan, M., Taly, A., & Yan, Q. (2017).** *Axiomatic Attribution for Deep Networks.* Proceedings of the 34th International Conference on Machine Learning (ICML 2017), PMLR 70, pp. 3319–3328.
81. **Zeiler, M. D., & Fergus, R. (2014).** *Visualizing and Understanding Convolutional Networks.* European Conference on Computer Vision (ECCV 2014), pp. 818–833 (Occlusion Sensitivity, pp. 825–827).

---

## 10. Guia Rápido para Redação Acadêmica (TCC / Dissertação)

* **Capítulo de Fundamentação Teórica**: utilize os **tratados, diretrizes abertas e livros-texto das Seções 1 e 2** (Cardiologia/ECG: *Braunwald*, *Guyton & Hall*, *Diretriz SBC 2022*, *Thygesen et al. 2018*, *Malmivuo & Plonsey 1995*; PDS e ML: *Diniz/Silva/Netto*, *Oppenheim & Schafer*, *Hastie/Tibshirani/Friedman 2009*, *Haykin 2001*).
* **Capítulo de Metodologia, Experimentos e Discussão**: cite os **artigos primários e diretrizes das Seções 3 a 9** para justificar os datasets (`MIMIC-IV-ECG`, `PTB-XL+`), parâmetros técnicos (`0,5–75 Hz`, `U-Ignore`, `AdamW`, `Optuna TPE`), arquiteturas 1D (`ResNet-1D`, `Mamba-2`, `Hybrid`), métricas em classes desbalanceadas (`Saito & Rehmsmeier 2015`), auditoria de viés (`TRIPOD+AI`) e fidelidade XAI (`Deletion/Insertion AUC`).
