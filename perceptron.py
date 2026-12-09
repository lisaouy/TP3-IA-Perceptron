import numpy as np
import matplotlib.pyplot as plt

# Motif de la lettre A
A = np.array([
    [0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 1, 0, 1, 0],
    [0, 0, 0, 0, 0]
])

# Motif de la lettre C
C = np.array([
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 1, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 0, 0, 0, 0]
])

def afficher_motifs():
    fig, axes = plt.subplots(1, 2)
    axes[0].imshow(A, cmap="gray_r")
    axes[0].set_title("A")
    axes[1].imshow(C, cmap="gray_r")
    axes[1].set_title("C")
    plt.show()

afficher_motifs()

THETA = 1.0

def heaviside(v):
    return (v >= 0).astype(int)

def propagation(W, x):
    return heaviside(W @ x - THETA)

