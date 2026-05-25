
# VQC MNIST Binary Classifier


---
A simple quantum machine learning project trained on the MNIST dataset to classify handwritten digits of 0 and 1 using a Variational Quantum Circuit with Image Compression

### How to Run the Code

---
First, clone this Github Repo via
```aiignore
git clone https://github.com/hanpokman/MNISTwithVQC.git
```

To train the model, simply run
```
python3 main.py
```
After the training pipeline is complete, the model will be saved with name _vqc_mnist_model.dill_ in the _src_ directory. To use this model, simply run
```
python3 testOutTrainedModel.py
```
This outputs a GUI that shows the uploaded image and the predicted value:

<img width="646" height="326" alt="Screenshot 2026-05-25 at 9 19 22 PM" src="https://github.com/user-attachments/assets/4c7b8ca6-1cd8-417b-8f70-df955af18b65" />

### Package Structure

---
```aiignore
MNISTwithVQC/
├── src                    
│   ├── dataExtractor.py        # Class to extract, downsize, and scale the MNIST images so that they can be processed
│   ├── trainingPipeline.py     # Class to train image classifier
│   ├── main.py                 # The main code that combines the two programs into a complete pipeline
│   └── testOutTrainedModel.py  # Test out the finished model
├── data
│   └── MNIST Dataset           # Not included during commit, but by running dataExtractor.py the data will be automatically downloaded
├── testingImages/
│   └── image (1).jpg           # A simple MNIST dataset sample I used
└── requirements.txt
```

### Pipeline

To begin, the dataExtract.py program will extract a certain amount of images from the MNIST dataset, specifically from the data of the 1s and 0s. Next, using PyTorch's _torch.nn.AdaptiveAvgPool2d(targetSize)_, the images are downsized from 28x28 to a target size (here 2x2 for easier computation). Next, a Min-Max Scaler is applied over the images so that the data can be sent to quantum state.

After that, in the _trainingPipeline.py_ program, we initialize the VQC with a ZZFeatureMap and an RealAmplitudes Ansatz.

