from pyexpat import features

import torch
from torchvision import datasets, transforms
from torch.utils.data import Subset

NUM_IMAGES = 50

class Dataset:
    def __init__(self, num_images):
        self.num_images = num_images
        self.transform = transforms.Compose([ # used to transform the loaded images from MNIST to tensors
            transforms.ToTensor()
        ])

        self.training_data = datasets.MNIST( # init dataset
                                root="../data",
                                train=True,
                                download=True,
                                transform=self.transform
                             )

    def extractData(self):
        indices0 = torch.where(self.training_data.targets == 0)[0][:self.num_images]
        indices1 = torch.where(self.training_data.targets == 1)[0][:self.num_images]

        selected_indices = torch.cat([indices0, indices1]).tolist()

        small_dataset = Subset(self.training_data, selected_indices)
        print(f"Length of Dataset: {len(small_dataset)}")
        return small_dataset

    def prepareData(self, targetSize=(2, 2)): # we will use AvgPool2D here

        dataset = self.extractData()

        features = []
        labels = []

        pool = torch.nn.AdaptiveAvgPool2d(targetSize)

        # print(f"Image Size Before Transformation: {dataset[0][0].shape}") # probably be sth like (1, 28, 28) -> (1, 4, 4)

        for idx in range(len(dataset)):
            img, label = dataset[idx]

            img_compressed = pool(img.unsqueeze(0)) # pool requires a 4D vector, so we add a batch dim to the front (0 means the index of the batch here, not index)
            img_compressed = img_compressed.squeeze(0) #get rid of it right away lmao

            # we have to flatten the image here from (1, 4, 4) --> (16), and then we just add it to the list of feature vectors (i.e images)
            features.append(img_compressed.flatten())
            labels.append(label)

        # stack it into tensors now so that we can actually do operations on it
        features = torch.stack(features)
        labels = torch.tensor(labels)

        return features, labels

    @staticmethod
    def minMaxScaler(features, featureRange=(0, 1)): #we use this to compress all values of feature vector between 0~1, so that it can be transformed into quantum states
        min_vals = features.min(dim=0, keepdim=True)[0] # dim = rows (hence each different feature/image), .min returns (values, index) --> so we only take [0] for values
        max_vals = features.max(dim=0, keepdim=True)[0]
        range_values = max_vals - min_vals
        range_values[range_values == 0] = 1 # prevents the case of min = max = 0, where range = 0 and we will be dividing by 0

        scaled = (features - min_vals) / range_values
        low, high = featureRange

        return scaled * (high - low) + low # doesn't do anything here, since we already compressed it to 0, 1

if __name__ == "__main__":

    data = Dataset(NUM_IMAGES)
    f, l = data.prepareData()
    f_scaled = data.minMaxScaler(f)

    X = f_scaled.numpy()
    y = l.numpy()

    print(f"Data shape: {X.shape}")
    print(f"Feature range: [{X.min():.3f}, {X.max():.3f}]")
    print(f"Class distribution: 0s={(y == 0).sum()}, 1s={(y == 1).sum()}")



