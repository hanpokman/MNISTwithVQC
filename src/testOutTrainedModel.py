from qiskit_machine_learning.algorithms import VQC
import matplotlib.pyplot as plt
import numpy as np
import cv2

class Display:
    def __init__(self, image, val):
        self.image = image
        self.predicted_value = val

    def show_image_with_prediction(self, true_value=None):
        image = self.image
        predicted_value = self.predicted_value
        # Reshape image if it's flattened
        if len(image.shape) == 1:
            grid_size = int(np.sqrt(len(image)))
            image = image.reshape(grid_size, grid_size)

        # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))

        # Display image on the left
        ax1.imshow(image, cmap='gray', interpolation='bilinear')
        ax1.set_title('Input Image', fontsize=12, fontweight='bold')
        ax1.axis('off')

        # Display prediction on the right
        ax2.axis('off')

        # Determine color (green if correct, red if incorrect or no true value)
        if true_value is not None:
            color = 'green' if predicted_value == true_value else 'red'
            status = "✓ Correct" if predicted_value == true_value else "✗ Incorrect"
            ax2.text(0.5, 0.6, f'Predicted:\n{predicted_value}',
                     fontsize=24, ha='center', va='center',
                     color=color, fontweight='bold',
                     transform=ax2.transAxes)
            ax2.text(0.5, 0.2, f'True: {true_value}\n{status}',
                     fontsize=12, ha='center', va='center',
                     color=color, transform=ax2.transAxes)
        else:
            ax2.text(0.5, 0.5, f'Predicted:\n{predicted_value}',
                     fontsize=24, ha='center', va='center',
                     color='blue', fontweight='bold',
                     transform=ax2.transAxes)

        ax2.set_title('Prediction Result', fontsize=12, fontweight='bold')

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    img = cv2.imread('../testingImages/image (1).jpg')
    cv_image = img.copy()
    cv_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if len(cv_image.shape) == 3:
        cv_image = cv2.cvtColor(cv_image, cv2.COLOR_RGB2GRAY)

    cv_image = cv_image / 255.0
    cv_image = cv2.resize(cv_image, (4, 4))
    my_image = cv_image.flatten()

    loaded_vqc = VQC.from_dill("vqc_mnist_model.dill")
    prediction = loaded_vqc.predict(my_image)

    displayObj = Display(img, prediction)

    displayObj.show_image_with_prediction(true_value=1)