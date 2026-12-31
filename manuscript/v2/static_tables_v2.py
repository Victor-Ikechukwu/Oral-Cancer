"""Text tables added in version 2. Reported results were read from the cited publications (abstract or full text) in December 2026."""
T = {}
T['sota'] = dict(head=['Study', 'Input', 'Task', 'Data', 'Unit of the split', 'Reported result'], left=True, size=7.5, w=[2.4, 2.4, 3.1, 2.6, 2.7, 3.0], rows=[
 ['#Clinical photographs', '', '', '', '', ''],
 ['Devindi et al. [@devindi]', 'Images and metadata', 'Benign or OPMD (with cancer)', '2271 images', 'Patient', 'Accuracy 81%'],
 ['Saldivia-Siracusa et al. [@saldivia]', 'Images', 'OPMD or OSCC', '778 images, 681 patients', 'Patient', 'AUROC 0.863, accuracy 0.799'],
 ['Talwar et al. [@talwar]', 'Images', 'Suspicious or not', '2178 images', 'Image, at random; second test set', 'F1 0.84; 0.73 on the second set'],
 ['Desai et al. [@desai]', 'Images', 'Suspicious or not', '518 images', 'Image, at random', 'AUROC 0.97, accuracy 88.6%'],
 ['Song et al. [@song]', 'Images', 'Suspicious or not', '2434 images', 'Five folds, unit not stated', 'Accuracy 88.7%'],
 ['#Histopathology, NDB-UFES', '', '', '', '', ''],
 ['de Lima et al. [@lima]', 'Images and metadata', 'OSCC or leukoplakia', '237 images', 'Not given in abstract', 'Balanced accuracy 83.24%'],
 ['Tafala et al. [@engproc]', 'Images and metadata', 'OSCC or leukoplakia', '792 images after augmentation', 'Not stated', 'Accuracy 0.97'],
 ['Pham [@pham]', 'Images', 'Dysplasia or none', '237 images', 'Image, five folds', 'AUROC 0.985, balanced accuracy 0.917'],
 ['Ganie et al. [@ganie]', 'Images', 'Three classes', '3763 patches', 'Patch; patient independence not verifiable', 'Macro F1 0.904'],
 ['Tafala et al. [@dpn]', 'Images', 'Not given in abstract', '3763 images', 'Not given in abstract', 'Accuracy 86.7%'],
 ['#This study', '', '', '', '', ''],
 ['Study A, gated fusion', 'Images and metadata', 'OPMD or none', '{{flow.images_final}} photographs, 325 patients', 'Patient', 'AUROC {{A.gated.auroc}}, balanced accuracy {{X.A.ref.gated.bacc}}'],
 ['Study B, image only', 'Images', 'OSCC or leukoplakia', '237 images, 77 lesions', 'Patient', 'AUROC {{B.image.auroc}}, balanced accuracy {{X.B.ref.image.bacc}}']])
T['orig'] = dict(head=['Method', 'Use in this study', 'Original source'], left=True, size=8.5, w=[4.6, 7.4, 4], rows=[
 ['ResNet, DenseNet, EfficientNetV2', 'Image encoders', '[@resnet;densenet;effv2]'], ['Attention-based multiple instance learning', 'Pooling of the images of one patient or lesion', '[@mil]'], ['Gated multimodal unit', 'Primary fusion method', '[@gmu]'], ['MetaBlock, MetaNet', 'Published fusion methods used as comparators', '[@metablock;metanet]'], ['Modality dropout', 'Study C', '[@moddrop]'], ['AdamW', 'Optimiser', '[@adamw]'], ['Probability calibration by logistic scaling', 'Recalibration', '[@niculescu]'], ['DeLong test', 'Check of the primary comparison', '[@delong]'], ['Scale-invariant features, random sample consensus', 'Search for shared tissue', '[@sift;ransac]'], ['Grad-CAM', 'Explanation maps', '[@gradcam]'], ['LIME, SLIC superpixels', 'Explanation maps', '[@lime;slic]'], ['Shapley additive explanations', 'Importance of metadata variables', '[@shap]']])
from static_tables import T as _S
T['dev'] = _S['dev']; T['dev']['rows'] = T['dev']['rows'] + [
 ['Ablations, published methods, explanations', 'None', 'Supplementary Notes 10 to 13', 'Planned after all results of Studies A to C were known, for version 2 of the manuscript, and written down before they were run.'],
 ['Fine-tuning of ResNet-50', 'Planned with the post hoc analyses', 'Not done', 'Dropped for lack of time before any run.'],
 ['Overlap with lesion outlines', 'On the most attended photograph of each patient', 'On every OPMD photograph with an outline', 'In a technical test on four patients, the most attended photograph often had no outline. Changed before the full run.'], ['Position of the Grad-CAM peak', 'Rule not specified', 'Centre of the strongest cell of the 7 by 7 map', 'The first highest pixel, used at first, lies on the image edge when the strongest cell is at the border. Corrected after the result was known.']]
