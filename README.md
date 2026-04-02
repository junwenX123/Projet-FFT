# Projet-FFT
# Transformée de Fourier rapide (FFT) et applications en calcul scientifique

Ce dépôt présente un projet de calcul scientifique centré sur l’implémentation **non récursive** de la transformée de Fourier rapide (FFT), ainsi que sur plusieurs applications numériques classiques : l’étude des **matrices circulantes**, la **résolution rapide de systèmes linéaires** et la **résolution numérique d’une équation de Poisson périodique**.

Ce travail s’inscrit dans une démarche de **modélisation mathématique**, de **calcul numérique** et de **programmation scientifique en Python**, avec une attention particulière portée à la validation théorique et expérimentale des méthodes.

---

## Objectifs du projet

Les objectifs principaux de ce projet sont les suivants :

- implémenter une méthode **itérative non récursive** de calcul de la FFT ;
- valider cette implémentation en la comparant aux fonctions de référence de `NumPy` ;
- exploiter la structure spectrale des **matrices circulantes** ;
- résoudre efficacement un système linéaire `Ax = b` à l’aide de la FFT ;
- appliquer ces outils à la résolution d’un problème aux dérivées partielles :  
  la résolution de `-u'' = f` sur `[0, 2\pi]` avec conditions aux limites périodiques.

---

## Contenu scientifique

### 1. Implémentation non récursive de la FFT

Le projet propose une implémentation **itérative** de la FFT fondée sur :

- le réordonnancement en **bit-reversal** ;
- des opérations de type **butterfly** ;
- une complexité en `O(N log N)`.

Les résultats obtenus sont comparés à `numpy.fft.fft` afin de vérifier la correction numérique de l’algorithme.

### 2. Matrices circulantes

On exploite ensuite les propriétés des matrices circulantes :

- identification du produit matriciel comme une **convolution discrète** ;
- calcul des valeurs propres via la FFT de la première colonne ;
- utilisation de la diagonalisation dans la base de Fourier pour résoudre rapidement `Ax = b`.

Cette partie met en évidence le lien fondamental entre **algèbre linéaire**, **analyse de Fourier** et **calcul rapide**.

### 3. Résolution d’une équation de Poisson périodique

Le projet traite enfin le problème :

```math
-u'' = f \quad \text{sur } [0, 2\pi]
