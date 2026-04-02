import numpy as np
import time
import matplotlib.pyplot as plt
from scipy.linalg import circulant

def iterative_fft(x):
    """
    methode non récursive de calcul de la FFT
    """
    N = len(x)
    
    if (N & (N - 1)) != 0:
        raise ValueError("longueur doit être puissance de 2(e.g., 2, 4, 8, 16, ...)")

    a = np.array(x, dtype=complex)
    
    j = 0
    for i in range(1, N):
        bit = N >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        
        if i < j:
            a[i], a[j] = a[j], a[i]


    longueur = 2
    while longueur<= N:
        # angle = -2 * pi / longueur
        angle = -2j * np.pi / longueur
        w_l = np.exp(angle)
        
        for i in range(0, N, longueur):
            w = 1 + 0j  
            for k in range(longueur // 2):
                u = a[i + k]
                v = a[i + k + longueur // 2] * w
                
                a[i + k] = u + v
                a[i + k + longueur// 2] = u - v
                
                w *= w_l
        
        longueur *= 2 

    return a

if __name__ == "__main__":

    N_sample = 1024
    sample_rate = 100.0
    t = np.arange(N_sample) / sample_rate
    signal = np.sin(2 * np.pi * 5.0 * t) + 0.5 * np.sin(2 * np.pi * 20.0 * t) + np.random.random(N_sample)

    print(f"calcul FFT N={N_sample} ")

    start_time = time.time()
    result1 = iterative_fft(signal)
    end_time = time.time()
    print(f"non récursive FFT fini，temps: {end_time - start_time:.6f} seconde")

    start_time = time.time()
    numpy_result = np.fft.fft(signal)
    end_time = time.time()
    print(f"Numpy FFT fini，temps:  {end_time - start_time:.6f} seconde")

   
    is_correct = np.allclose(result1, numpy_result)

    print("-" * 30)
    if is_correct:
        print("Vérification réussie !")
        print("Les résultats FFT non récursifs sont cohérents avec les résultats de la bibliothèque standard Numpy.")
        
        max_error = np.max(np.abs(result1 - numpy_result))
        print(f"Erreur absolue maximale: {max_error:.2e}")
    else:
        print("La vérification a échoué. Les résultats sont incohérents")
        
# Exercice 2.1     
# (Ax)_i = somme_{j=0}^{N-1} A_{i,j} * x_j
# Pour cette matrice circulante, on a :
# A_{i,j} = c_{(j - i) mod N}
# Donc :
# (Ax)_i = somme_{j=0}^{N-1} c_{(j - i) mod N} * x_j
# Pour obtenir une expression du type somme d_{(i-j)}*x_j, il suffit de poser :
# d_{(i-j) mod N} = c_{(j-i) mod N}
# On remarque que (j - i) ≡ -(i - j) mod N. Ainsi, si on pose :
#     d_k := c_{(-k) mod N} = c_{(N - k) mod N}
# alors on obtient bien :
#     d_{(i-j) mod N} = c_{(j-i) mod N}
#  On peut aussi écrire explicitement le vecteur d :
#     d = (d0, d1, ..., d_{N-1})
#       = (c0, c_{N-1}, c_{N-2}, ..., c1)
# Autrement dit : d est exactement la **première colonne** de la matrice A.

def my_fft(x):
    return iterative_fft(x)

def my_ifft(x):
    return np.fft.ifft(x)

# Exercice 2.2(a)
def circulantmatrice(rang1):

    col1 = np.roll(rang1[::-1], 1)
    col1[0] = rang1[0] 
    
    return circulant(col1)

N = 8 
c = np.random.rand(N) + 1j * np.random.rand(N)
A = circulantmatrice(c)


print("-" * 30)

# -----------------------------------------------------------
# Exercice 2 - Part 2(b): calcul de valeur propre
# méthode 1
eigenvalues_linalg, eigenvectors_linalg = np.linalg.eig(A)

# méthode 2: FFT
# Les valeurs propres d'une matrice circulante sont égales à la FFT 
# de sa première colonne.
col1 = A[:, 0]
eigenvalues_fft = my_fft(col1)

print("comparaison de valeur propre:")
print("Numpy linalg.eig:", np.round(np.sort(np.abs(eigenvalues_linalg))[:4], 4))
print("FFT       :", np.round(np.sort(np.abs(eigenvalues_fft))[:4], 4))

is_close = np.allclose(np.sort(np.abs(eigenvalues_linalg)), 
                       np.sort(np.abs(eigenvalues_fft)))
print(f"resultat {'consistant' if is_close else 'inconsistant'}")
print("-" * 30)

# -----------------------------------------------------------
# Exercice 2 - Part 2(c):  Ax = b
# -----------------------------------------------------------
# Ax = d*x
# où * désigne la convolution 
# DFT(d * x) = DFT(d) ⊙ DFT(x)
# où ⊙ est le produit terme à terme
# <=>  DFT(d * x) = DFT(b)
# <=>  DFT(d) ⊙ DFT(x) = DFT(b)
# DFT(x)  =DFT(b)/DFT(d)  
#  x = IFFT(DFT(x) )

def solve_system(first_col, b):
    """
     résoudre le problème  Ax = b par FFT
    """
    lambdas = my_fft(first_col)
    B = my_fft(b)
    X = B / lambdas
    x = my_ifft(X)
    
    return x
b = np.random.rand(N) + 1j * np.random.rand(N)
xfft = solve_system(col1, b)
x_numpy = np.linalg.solve(A, b)

print("Ax = b vérification :")
error = np.linalg.norm(xfft - x_numpy)
print(f"Erreur absolue: {error:.2e}")

if error < 1e-10:
    print("validation de la méthode 2(c)！")
else:
    print(" Vérification échouée.")



# -----------------------------------------------------------
# Exercice 3
# -----------------------------------------------------------
# Résolution de l'équation de Poisson
# -----------------------------------------------------------------------------
# Problème : Résoudre -u'' = f sur [0, 2π] avec conditions aux limites périodiques.
#
# 1. Solution analytique (Série de Fourier) :
#    Développement : u(x) = Σ û_k * e^{ikx} et f(x) = Σ f_hat_k * e^{ikx}.
#    Substitution : Σ k² * û_k * e^{ikx} = Σ f_hat_k * e^{ikx}.
#    - Pour k ≠ 0 : û_k = f_hat_k / k².
#    - Pour k = 0 :  f_hat_0 = 0 (moyenne de f nulle).
#      Par convention d'unicité, on fixe û_0 = 0 (moyenne de u nulle).
#    Forme finale : u(x) = Σ_{k≠0} (f_hat_k / k²) * e^{ikx} + C.
#
# 2. Méthode numérique (Différences finies + FFT) :
#    Discrétisation : h = 2π / N, x_j = j * h.
#    Schéma centré : -u''(x_j) ≈ (-u_{j-1} + 2u_j - u_{j+1}) / h² = f_j.
#    Forme matricielle : Au = f, où A est une matrice circulante.
#    Première colonne : c_col = (1/h²) * [2, -1, 0, ..., 0, -1]ᵀ.
#
#    Résolution via la stratégie 2(c) :
#    1. λ = FFT(c_col).
#    2. f_hat = FFT(f).
#    3. û = f_hat / λ (si λ_0 ≈ 0, alors û_0 = 0).
#    4. u = IFFT(û)
N = 64                 
L = 2 * np.pi          
h = L / N               
x = np.linspace(0, L, N, endpoint=False) 


# -----------------------------------------------------------
# 2. Exercice 3.2
# -----------------------------------------------------------
def solve_e3(f_vec, h):
    N = len(f_vec)
    col = np.zeros(N)
    col[0] = 2
    col[1] = -1
    col[-1] = -1
    col = col / (h**2)
    lambdas = np.fft.fft(col)
    fc = np.fft.fft(f_vec)
    uc = np.zeros_like(fc)
    mask = np.abs(lambdas) > 1e-10
    uc[mask] = fc[mask] / lambdas[mask]
    uc[~mask] = 0
    us = np.fft.ifft(uc)
    
    return us.real


# -----------------------------------------------------------
# 3.Exercice 3.3
# -----------------------------------------------------------
test_cases = [
    (np.cos(4 * x), 16 * np.cos(4 * x), "16 * cos(4x)"),
    
    (np.sin(x) + 0.5 * np.cos(4 * x), np.sin(x) + 8 * np.cos(4 * x), "sin(x) + 8 * cos(4x)"),
    
    (np.sin(2*x) - np.sin(5*x), 4*np.sin(2*x) - 25*np.sin(5*x), "4*sin(2x) - 25*sin(5x)")
]

for i, (u_exact, f, f_desc) in enumerate(test_cases):
    print(f"\n--- cas{i+1} ---")
    
    u_numerical = solve_e3(f, h) 
    
   
    print(f"fonction test f(x) = {f_desc}")

    error = np.linalg.norm(u_numerical - u_exact) / np.sqrt(N)
    print(f"erreur (L2 Norm): {error:.2e}")

    plt.figure(figsize=(10, 4))
    plt.plot(x, u_exact, 'k-', linewidth=2, label='Exact Solution $u(x)$')
    plt.plot(x, u_numerical, 'r--', linewidth=2, marker='o', markevery=4, label='Finite Difference + FFT')
    plt.title(f"Test Case {i+1}: $-u''=f$ (N={N})")
    plt.xlabel("x")
    plt.ylabel("u(x)")
    plt.legend()
    plt.grid(True)
    plt.show()
