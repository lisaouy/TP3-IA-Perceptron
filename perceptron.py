import numpy as np
import matplotlib.pyplot as plt


A = np.array([
    [0, 1, 1, 1, 0],
    [0, 1, 0, 1, 0],
    [0, 1, 1, 1, 0],
    [0, 1, 0, 1, 0],
    [0, 0, 0, 0, 0]
])

C = np.array([
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 1, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 0, 0, 0, 0]
])

x_A = A.flatten()
x_C = C.flatten()

Y_A = [1, 0]
Y_C = [0, 1]

THETA = 1 


def init_poids():
    return np.random.uniform(0, 0.1, size=(2, 25))


def heaviside(u):
    if u >= 0:
        return 1
    return 0


def propagation(W, x):
    "Équation (1) : calcule la sortie des 2 neurones."
    sorties = []
    for i in range(2):                  
        somme = 0
        for j in range(25):             
            somme = somme + W[i][j] * x[j]
        u = somme - THETA
        sorties.append(heaviside(u))
    return sorties


def apprentissage(W, x, y_cible, mu):
    "Équation (2) : corrige les poids."
    y = propagation(W, x)
    for i in range(2):
        erreur = y_cible[i] - y[i]
        for j in range(25):
            W[i][j] = W[i][j] + mu * erreur * x[j]
    return y



def afficher_motifs():
    fig, axes = plt.subplots(1, 2)
    axes[0].imshow(A, cmap="gray_r")
    axes[0].set_title("A")
    axes[1].imshow(C, cmap="gray_r")
    axes[1].set_title("C")
    plt.show()


afficher_motifs()