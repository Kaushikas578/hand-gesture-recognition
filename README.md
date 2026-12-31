# Hand Gesture Recognition (Task 04)

Classifies 10 hand gestures from images using HOG features
and a linear SVM.

Dataset: a preprocessed subset of 3,000 LeapGestRecog images
from github.com/DarenAnanta/hand-gesture-cnn

Test accuracy: 99.2% (random 80/20 split). Similar frames from the
same people can appear in both sets, so accuracy on new people
is likely to be lower.

![Confusion matrix](confusion_matrix.png)

![Sample predictions](sample_predictions.png)

Tools: Python, scikit-learn, scikit-image, matplotlib
