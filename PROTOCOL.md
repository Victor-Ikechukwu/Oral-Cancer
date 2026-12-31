# Analysis protocol, Study A (fixed 31 December 2026, before any model was trained)

**Cohort.** SMART-OM clean images linked to one patient and one metadata row (code/build_cohort_smartom.py; flow in results/studyA_cohort_flow.json).
Change from the approved design: all 20 cancer photographs carry no patient ID or metadata, so they cannot enter a patient-level fusion study. The positive class is OPMD, not "OPMD or cancer".

**Unit and label.** Patient. Positive = at least one photograph filed under OPMD. Identical files filed under two classes are kept once with the more severe label.

**Inputs.** Up to eight photographs per patient; metadata = age, sex, smoking, chewing, arecanut, alcohol (use and years), any habit, diabetes, hypertension. Never inputs: the clinical-findings sheet, camp, camera, file names, image counts.

**Validation.** Patient-stratified 5-fold cross-validation, stratified by label x camp, repeated 5 times. Hyperparameters and encoder choice are selected by inner cross-validation on training folds only.

**Primary endpoint.** Pooled out-of-fold patient AUROC, predictions averaged over repeats.
**Primary comparison.** Gated fusion versus the better single-modality model (photograph only or metadata only). Two-sided paired patient bootstrap (2,000 resamples), alpha 0.05. DeLong as a check.
**Secondary.** Other fusion variants (Holm-corrected); AUPRC; sensitivity and specificity at the training-fold 90%-sensitivity threshold; Brier score; calibration slope and error; buccal-image-level results.

**Confounding.** Camp and OPMD are strongly associated. AUROC within camp (only patient pairs from the same camp) is reported beside every pooled AUROC. A fusion gain is claimed only if both agree in direction. Shortcut baselines: camp only; camera only.

**Sensitivity analyses.** (1) drop images with conflicting labels; (2) drop patients whose image label disagrees with the clinical sheet; (3) drop patients with stripped camera data; (4) image-level random split versus patient split.

Deviations and additions (all dated 31 December 2026):
1. Sensitivity analysis 1. Planned: drop images with conflicting labels. Done: exclude the 12 patients who have such images. Reason: dropping only the images turned 10 OPMD patients into negatives, which is itself a labelling error. Changed after the main Study A result was known and before this analysis was run.
2. Added after the main Study A result: baselines that see only which views are present (patient level) or only the anatomical site (image level).
3. The number of models trained per GPU batch was reduced for Study B because memory was full. This does not change any model.
4. Study C comparator. The joint model repeats lesions of the smaller cohort to balance the two. The separate Study B model now repeats them equally, so both see each lesion equally often per epoch. Changed after a one-epoch technical test and before the Study C run.
5. Added after the main Study B result: baselines that see only image count or colour statistics (code/shortcuts_B.py).

# Analysis protocol, Study B (fixed 31 December 2026, before any Study B model was trained)

**Cohort.** NDB-UFES, 237 images, 77 lesions, 69 patients: 29 OSCC, 30 leukoplakia with dysplasia, 18 without (counts from the released CSV; the data paper says 30 OSCC lesions).
**Unit and label.** Lesion. Primary: OSCC versus leukoplakia. Secondary: three risk levels (no dysplasia, dysplasia, OSCC).
**Image input.** Each image gives 12 tiles (4 x 3 grid, 256 px after halving resolution) plus one whole-field view; a lesion is the bag of all of them.
**Metadata.** Tier 1 (primary): age group, sex, skin colour, tobacco, alcohol, sun exposure, with "not informed" indicators. Tier 2 (secondary): tier 1 plus lesion site and size. Lesion colour, surface and biopsy type are described in the data paper but absent from the released CSV.
**Validation.** As Study A, with 10 repeats; folds grouped by patient. SIFT/RANSAC found 7 cross-patient matches; inspection showed different tissue sharing a camera artefact. Those patients are kept in one fold anyway (62 groups).
**Primary comparison.** Gated fusion versus the better single modality; paired bootstrap resampling patients.

# Study C (fixed at the same time)

One network with cohort-specific image projections and shared attention, metadata and output layers, trained on both cohorts, versus the same network trained on each cohort alone. Common metadata: age, sex, tobacco, alcohol. Results are reported within each cohort. Missing-modality test: metadata or images withheld at test time, with and without modality dropout in training.

# Post hoc extension for manuscript version 2 (written 31 December 2026, after all results above were known and before any analysis below was run)

Everything here is exploratory. The primary comparison, its data, folds and results do not change. P values below are unadjusted unless stated and support no confirmatory claim.

**Common rules.** Same cohorts, patient-level folds and repeats as Studies A and B. The encoder for each outer fold is the one already chosen by the image-only model. Epochs are chosen by the same inner cross-validation. Reruns of the unchanged image and gated models measure the variation caused by random computation alone.

1. **Ablations on frozen features.** Encoder (existing results) and the average of all six encoders; pooling (attention, mean, maximum); number of principal components (16, 32, 64, 128); view information (Study A: anatomical-view indicator removed; Study B: tiles only, whole field only); metadata groups kept alone or removed (Study A: demographics, habits, comorbidity; Study B: demographics, habits, and lesion site and size from tier 2). Each is compared with the unchanged model by paired bootstrap.
2. **Published fusion methods on identical folds.** MetaBlock, MetaNet, affine modulation (DAFT) and gated Kronecker fusion (Pathomic Fusion), adapted to act on frozen image features, tuned exactly as our own fusion models. Reported whatever the ranking. Holm correction over the four methods within each study.
3. **Fine-tuning.** ResNet-50 trained end to end at 224 px: image only, concatenation, gated fusion and MetaBlock. Fixed settings, no selection: 8 epochs, AdamW, learning rate 1e-4 (encoder) and 1e-3 (new layers), cosine decay, flips, random crops and colour jitter. Study A: trained on image labels, patient score = maximum over photographs (a patient is positive if any photograph is). Study B: trained on the 13 views per image with the lesion label, lesion score = mean. As many of the first repeats as time allows, the same number for every model; compared with frozen ResNet-50 on the same repeats.
4. **Explanations.** Gated model with one convolutional encoder per study, the one chosen most often among convolutional networks by inner cross-validation (DenseNet-121 in Study A, ResNet-50 in Study B). Repeat 1 only; every unit is explained by the model that did not train on it. For each unit the image or tile with the highest attention weight is explained. Study A: all 64 patients with OPMD and 64 without, drawn at random (seed 0). Study B: all 77 lesions. Maps: Grad-CAM at the last convolutional layer and LIME (SLIC superpixels, 1000 perturbations, weighted ridge regression), both for the fused OPMD or OSCC logit.
   Checks: deletion and insertion curves against random and centre-weighted maps; agreement of Grad-CAM and LIME; change of the maps after the encoder or the classifier weights are randomised; in Study A, overlap with the lesion outlines released with SMART-OM (pointing game and share of the map inside the outline, against the area share expected by chance).
   Example images are chosen by rule, not by appearance: within each outcome (true positive, false negative, false positive, true negative) the case with the most extreme or, for a further panel, the median prediction.
5. **Metadata importance.** Shapley values of the gated model for each metadata variable (sampling, training patients as background) and permutation importance on held-out patients.

Addition (31 December 2026, after a technical test on four patients and before the full explanation run): in several test patients the photograph with the highest attention was not the one filed as OPMD, so it had no outline. Localisation is therefore measured on every OPMD photograph with a released outline, and the share of OPMD patients whose most attended photograph is an OPMD photograph is also reported.

Change (31 December 2026, before any fine-tuning was run or timed): item 3, fine-tuning, is dropped because of a time limit set by the user. No fine-tuning result exists. All other items stay as planned.

Correction (31 December 2026): the first MetaBlock runs (AUROC 0.9008 in Study A, 0.6487 in Study B) omitted the batch normalisation that the original applies to both metadata maps. The image features were therefore almost switched off at the start of training. This was found because the Study B value was far below every other image-based model. The maps now have unit-norm rows with a learned scale (starting at 1) and shift (starting at 0), and both studies are run again once. The corrected result is reported whatever it is, and the first values stay on record here and in the results files.

Result of the correction: AUROC 0.8949 in Study A and 0.6078 in Study B, so the missing normalisation was not the cause of the low value. The corrected runs are the reported ones. One diagnostic follows, to tell a fault in the code from a property of the method: the factor that multiplies the image features starts at 1 instead of 0, and nothing else changes. It is reported as a diagnostic only and does not replace the reported value.

Result of the diagnostic: AUROC 0.9131 in Study A and 0.7011 in Study B. The Study B value rises but stays far below the other methods. All three sets of values are given in Supplementary Note 11.

Correction of the Grad-CAM peak (31 December 2026, after the result was known): the peak was first taken as the first highest pixel of the enlarged map. Enlarging the 7 by 7 map leaves flat areas in the outer 16 pixels, so when the strongest cell is at the border this rule returns the extreme edge of the photograph. The peak is now the centre of the strongest cell. It was recomputed from the saved maps, without new model runs. On the 120 outlined photographs of 63 patients the hit rate changes from 0.042 to 0.058, and the mean share of the strongest cell inside the outline is 0.067. The outline covers 0.260 of the image on average. The strongest cell is in the outer ring in 0.817 of these photographs (24 of 49 cells, or 0.490, are in that ring). As an added check, the same was counted for the explained cases of Study A: 0.859 of patients without OPMD and 0.797 of patients with OPMD. The border concentration is therefore not specific to lesions and may partly be an effect of the encoder. No other result changes.
