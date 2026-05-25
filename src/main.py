from dataExtractor import Dataset
from trainingPipeline import Train

if __name__ == "__main__":
    NUM_IMAGES = 100  # Start with fewer images for testing

    print("Loading and preprocessing data...")
    data = Dataset(NUM_IMAGES)
    f, l = data.prepareData(targetSize=(4, 4))  # 4x4 = 16 features
    f_scaled = data.minMaxScaler(f)

    X = f_scaled.numpy()
    y = l.numpy()

    print(f"Data shape: {X.shape}")
    print(f"Feature range: [{X.min():.3f}, {X.max():.3f}]")
    print(f"Class distribution: 0s={(y == 0).sum()}, 1s={(y == 1).sum()}")

    # Create trainer
    train = Train(X, y)

    # Option 1: Use Aer with statevector (good for <12 qubits)
    # train.train(use_aer=True, method='statevector')

    # Option 2: Use Aer with matrix_product_state (for 12-20 qubits)
    train.train(use_aer=True, method='matrix_product_state')

    # Option 3: Use default StatevectorSampler
    # train.train(use_aer=False)