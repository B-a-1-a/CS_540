import numpy as np
import matplotlib.pyplot as plt
from hw3 import (
    load_and_center_dataset,
    get_covariance,
    get_eig,
    project_and_reconstruct_image,
    display_image
)

def main():
    print("Loading dataset...")
    X = load_and_center_dataset('celeba_60x50.npy')
    
    print("Computing covariance...")
    S = get_covariance(X)
    
    print("Computing Eigenvectors (k=75)...")
    Lambda, U = get_eig(S, 75)
    
    celeb_idx = 34 # try out different indices to choose your favorite celebrity!
    x = X[celeb_idx]
    
    print("Loading high-res image...")
    # This might be flattened, display_image handles reshaping now
    x_fullres = np.load('celeba_218x178x3.npy')[celeb_idx]
    
    print("Reconstructing...")
    reconstructed = project_and_reconstruct_image(x, U)
    
    print("Displaying...")
    fig, ax1, ax2, ax3 = display_image(x_fullres, x, reconstructed)
    plt.show() # Call this separately for testing, NOT in your function

if __name__ == "__main__":
    main()
