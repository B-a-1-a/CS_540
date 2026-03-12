1 Assignment Goals
• Explore Principal Component Analysis (PCA) and the related Python packages (numpy, scipy, and
matplotlib)
• Implement N-gram character-level language models for text generation and analysis
• Understand fundamental concepts in both computer vision and natural language processing
2 Summary
In this project, you’ll be implementing two complementary machine learning systems: (1) a facial analysis
program using PCA for computer vision, and (2) an N-gram character-level language model for natural
language processing. You’ll continue to build your Python skills across both domains. We’ll walk you
through both processes step-by-step (at a high level).
3 Packages Needed for this Project
You are only allowed to use Python3 standard library as well as NumPy, SciPy, and matplotlib (installation
instructions linked). You should use a SciPy version >= 1.5.0 and the following import commands:
>>> from scipy.linalg import eigh
>>> import numpy as np
>>> import matplotlib.pyplot as plt
>>> import math, random
4 Dataset
You will be using part of the CelebFaces Attributes (CelebA) dataset [2]. The original full-resolution dataset
contains 202, 599 sample images of 10, 177 celebrities, each of size 218 × 178. This dataset also contains 40
attribute annotations for computer vision tasks, which we will not use in this HW. To avoid extremely large
computations on our CPU, we will use a small subset of CelebA and compress our images from 218 × 178 to
60 × 50 . We use n to refer to the number of images (n = 100) and d to refer to the number of features (in
this case, pixels) for each sample image (d = 60 × 50 = 3000). Note, we’ll use xi to refer to the ith sample
image which is a d-dimensional feature vector.
Note: The setup here is different from the example in the PCA lecture. In the lecture, we have a single
large image divided into multiple patches, treating each patch as a data point xi. Here we have multiple
(n = 100) small images, each of which is treated as a data point xi.
The dataset is saved in the celeba_60x50.npy file, which you will find in the hw3.zip file on Canvas.
We also provide a full-resolution version of this dataset in celeba_218x78x3.npy, which you will use for
visualization. The .npy file format is used to store numpy arrays. We will test your code only using this
provided dataset.

5 Program Specification
This homework consists of two parts: Part A: Principal Component Analysis and Part B: N-gram
Language Models. Implement all the required Python functions in hw3.py.


Part A: Principal Component Analysis([60] points)
Implement these seven Python functions to perform PCA on the dataset:
1. load_and_center_dataset(filename): load the dataset from the provided .npy file, center it around
the origin, and return it as a numpy array of floats.
2. get_covariance(dataset): calculate and return the covariance matrix of the dataset as a numpy
matrix (d × d array).
3. get_eig(S, k): perform eigendecomposition on the covariance matrix S and return a diagonal matrix
(numpy array) with the largest k eigenvalues on the diagonal in descending order, and a matrix (numpy
array) with the corresponding eigenvectors as columns.
4. get_eig_prop(S, prop): similar to get_eig, but instead of returning the first k, return all eigenval-
ues and corresponding eigenvectors in a similar format that explain more than a prop proproportion
of the variance (specifically, please make sure the eigenvalues are returned in descending order).
5. project_and_reconstruct_image(image, U): project each d × 1 image into your m-dimensional sub-
space (spanned by m vectors of size d × 1) and return the new representation as a d × 1 numpy
array.
6. project_reconstruct_with_gaussian_noise(image, U, sigma, seed): first project the d × 1 im-
age into the m-dimensional PCA subspace (spanned by the columns of U ), add i.i.d. Gaussian noise
N (0, σ2) to the resulting PCA coefficients (use seed to make the randomness reproducible), then re-
construct the image back in the original d-dimensional space and return the reconstructed d × 1 numpy
array.
7. display_image(im_orig_fullres, im_orig, im_reconstructed): use matplotlib to display a vi-
sual representation of the original (full-res) image, original (low-res + grayscale) image and the recon-
structed (low-res + grayscale) image side-by-side.


