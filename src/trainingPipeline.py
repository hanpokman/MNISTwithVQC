from qiskit_machine_learning.algorithms import VQC
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_algorithms.optimizers import COBYLA, SPSA
from qiskit.primitives import BackendSamplerV2 as BackendSampler
from qiskit_aer import AerSimulator
from sklearn.model_selection import train_test_split
from qiskit_machine_learning.utils.loss_functions import CrossEntropyLoss
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import numpy as np


class Train:
    def __init__(self, X, y):
        self.X = X
        self.y = y

    @staticmethod
    def visualize_vqc_results(vqc_model, X_train, y_train, X_test, y_test,
                              training_history):
        """Comprehensive visualization of VQC training and results"""

        # Get predictions
        y_pred_train = vqc_model.predict(X_train)
        y_pred_test = vqc_model.predict(X_test)

        # Create figure with subplots
        fig = plt.figure(figsize=(16, 12))

        # 1. Training Loss / Objective Function
        ax1 = fig.add_subplot(2, 3, 1)
        if len(training_history['iterations']) > 0:
            ax1.plot(training_history['iterations'], training_history['objective_values'],
                     'b-', linewidth=2, marker='o', markersize=3)
            ax1.set_xlabel('Iteration', fontsize=12)
            ax1.set_ylabel('Objective Value (Loss)', fontsize=12)
            ax1.set_title('Training Loss Over Iterations', fontsize=14, fontweight='bold')
            ax1.grid(True, alpha=0.3)

        # 2. Feature Map Circuit Visualization
        ax2 = fig.add_subplot(2, 3, 2)
        n_qubits = X_train.shape[1]  # Dynamically get number of qubits
        ax2.set_xlim(-0.5, n_qubits - 0.5)
        ax2.set_ylim(-0.5, 2.5)
        ax2.set_title('Feature Map Structure (ZZFeatureMap)', fontsize=14, fontweight='bold')

        # Draw qubit lines
        for i in range(n_qubits):
            ax2.axhline(y=i, color='gray', linewidth=0.5, alpha=0.5)
            ax2.text(-0.3, i, f'q{i}', ha='right', va='center', fontsize=8)

        # Draw entangling layers (simplified representation)
        colors = ['red', 'blue', 'green', 'orange']
        for rep in range(2):
            y_offset = rep * 1.0
            for i in range(n_qubits - 1):
                ax2.plot([i, i + 1], [y_offset, y_offset], color=colors[rep % len(colors)],
                         linewidth=2, alpha=0.7)
                ax2.scatter(i, y_offset, color='red', s=50, zorder=5)
            ax2.scatter(n_qubits - 1, y_offset, color='red', s=50, zorder=5)

        ax2.set_xlabel('Qubit Index', fontsize=12)
        ax2.set_ylabel('Layer / Repetition', fontsize=12)
        ax2.set_yticks([0, 1])
        ax2.set_yticklabels(['Rep 1', 'Rep 2'])
        ax2.grid(False)

        # 3. Feature Distribution Heatmap
        ax3 = fig.add_subplot(2, 3, 3)
        im = ax3.imshow(X_train[:50].T, aspect='auto', cmap='viridis', vmin=0, vmax=1)
        ax3.set_xlabel('Sample Index', fontsize=12)
        ax3.set_ylabel('Feature Index', fontsize=12)
        ax3.set_title('Feature Distribution (First 50 training samples)', fontsize=14, fontweight='bold')
        fig.colorbar(im, ax=ax3, label='Feature Value')

        # 4. Confusion Matrix
        ax4 = fig.add_subplot(2, 3, 4)
        cm_test = confusion_matrix(y_test, y_pred_test)
        cm_display = ConfusionMatrixDisplay(confusion_matrix=cm_test,
                                            display_labels=['Digit 0', 'Digit 1'])
        cm_display.plot(ax=ax4, cmap='Blues', values_format='d')
        ax4.set_title('Confusion Matrix (Test Set)', fontsize=14, fontweight='bold')

        # 5. Accuracy Comparison Bar Chart
        ax5 = fig.add_subplot(2, 3, 5)
        train_acc = vqc_model.score(X_train, y_train)
        test_acc = vqc_model.score(X_test, y_test)

        bars = ax5.bar(['Training', 'Test'], [train_acc, test_acc],
                       color=['steelblue', 'coral'], alpha=0.8, edgecolor='black', linewidth=1.5)
        ax5.set_ylim([0, 1.05])
        ax5.set_ylabel('Accuracy', fontsize=12)
        ax5.set_title('Model Accuracy', fontsize=14, fontweight='bold')
        ax5.grid(True, alpha=0.3, axis='y')

        # Add value labels on bars
        for bar, acc in zip(bars, [train_acc, test_acc]):
            ax5.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                     f'{acc:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

        # 6. Prediction Examples
        ax6 = fig.add_subplot(2, 3, 6)
        sample_indices = [0, 1, 2, 3]
        sample_predictions = y_pred_test[sample_indices]
        sample_truth = y_test[sample_indices]

        for i, idx in enumerate(sample_indices[:4]):
            row = i // 2
            col = i % 2
            sub_ax = plt.Subplot(fig, (2, 2, i + 1))
            fig.add_subplot(sub_ax)

            # Calculate grid size dynamically
            grid_size = int(np.sqrt(X_train.shape[1]))
            img_grid = X_test[idx].reshape(grid_size, grid_size)
            sub_ax.imshow(img_grid, cmap='gray', interpolation='bilinear', vmin=0, vmax=1)

            color = 'green' if sample_predictions[i] == sample_truth[i] else 'red'
            sub_ax.set_title(f'Pred: {int(sample_predictions[i])} | True: {int(sample_truth[i])}',
                             color=color, fontsize=10, fontweight='bold')
            sub_ax.axis('off')

        ax6.set_title('Sample Predictions', fontsize=14, fontweight='bold')
        ax6.axis('off')

        fig.suptitle('VQC Classification Results: MNIST 0 vs 1', fontsize=18, fontweight='bold', y=0.98)
        fig.tight_layout()
        plt.show()

        # Print summary statistics
        print("\n" + "=" * 60)
        print("MODEL PERFORMANCE SUMMARY")
        print("=" * 60)
        print(f"Training Accuracy: {train_acc:.4f} ({train_acc * 100:.2f}%)")
        print(f"Test Accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)")
        print(f"Training Samples: {len(X_train)}")
        print(f"Test Samples: {len(X_test)}")
        print(f"Total Qubits: {X_train.shape[1]}")
        print(f"Feature Map: ZZFeatureMap (reps=2)")
        print(f"Ansatz: RealAmplitudes (reps=3)")
        print(f"Optimizer: COBYLA (maxiter=100)")
        if len(training_history['objective_values']) > 0:
            print(f"Final Objective Value: {training_history['objective_values'][-1]:.6f}")
        print("=" * 60)

        print("\nClassification Report (Test Set):")
        print(classification_report(y_test, y_pred_test, target_names=['Digit 0', 'Digit 1']))

    def train(self, use_aer=True, method='statevector'):
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )

        n_qubits = X_train.shape[1]

        # Create circuits
        feature_map = ZZFeatureMap(feature_dimension=n_qubits, reps=2, entanglement='linear')
        ansatz = RealAmplitudes(num_qubits=n_qubits, reps=3)

        if use_aer:
            print(f"\nUsing AerSimulator with method='{method}'")
            backend = AerSimulator(method=method)

            # Transpile circuits BEFORE passing to VQC
            from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
            pm = generate_preset_pass_manager(backend=backend, optimization_level=1)

            feature_map = pm.run(feature_map)
            ansatz = pm.run(ansatz)
            print("  - Circuits transpiled for backend")

            sampler = BackendSampler(backend=backend)
        else:
            from qiskit.primitives import StatevectorSampler as Sampler
            sampler = Sampler()

        optimizer = COBYLA(maxiter=100)

        training_history = {'iterations': [], 'objective_values': []}

        def callback(weights, objective_value):
            training_history['iterations'].append(len(training_history['iterations']) + 1)
            training_history['objective_values'].append(objective_value)
            if len(training_history['iterations']) % 10 == 0:
                print(f"Iteration {len(training_history['iterations'])}: Loss = {objective_value:.6f}")

        vqc = VQC(
            feature_map=feature_map,
            ansatz=ansatz,
            optimizer=optimizer,
            loss=CrossEntropyLoss(),
            sampler=sampler,
            callback=callback
        )

        print("\n" + "=" * 50)
        print("VQC Configuration:")
        print(f"  - Total qubits: {n_qubits}")
        print(f"  - Sampler: {type(sampler).__name__}")
        if use_aer:
            print(f"  - Backend: AerSimulator ({method})")
        print("=" * 50)

        vqc.fit(X_train, y_train)
        # After vqc.fit(X_train, y_train)
        vqc.to_dill("vqc_mnist_model.dill")

        train_score = vqc.score(X_train, y_train)
        test_score = vqc.score(X_test, y_test)

        print(f"\nTrain Accuracy: {train_score:.4f}")
        print(f"Test Accuracy: {test_score:.4f}")

        return vqc, train_score, test_score