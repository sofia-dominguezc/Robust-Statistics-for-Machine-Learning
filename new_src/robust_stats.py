import numpy as np
import subprocess
import tempfile
import os
import json

def call_julia_function(func_name, reps, **kwargs):
    """
    Call a Julia function with a numpy array and additional parameters.
    """
    # Create temporary files
    with tempfile.NamedTemporaryFile(suffix='.npy', delete=False) as f:
        np.save(f, reps)
        array_path = f.name

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        params = {"function": func_name, **kwargs}
        json.dump(params, f)
        params_path = f.name

    with tempfile.NamedTemporaryFile(suffix='.npy', delete=False) as f:
        output_path = f.name

    try:
        julia_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robust_stats.jl")
        result = subprocess.run(
            ["julia", julia_script, array_path, params_path, output_path],
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            raise RuntimeError(f"Julia failed with code {result.returncode}\nStdout: {result.stdout}\nStderr: {result.stderr}")

        if "SUCCESS" not in result.stdout:
            raise RuntimeError(f"Julia didn't signal success\nStdout: {result.stdout}\nStderr: {result.stderr}")

        return np.load(output_path)
    
    finally:
        # Clean up temp files
        try:
            os.unlink(array_path)
            os.unlink(params_path)
            os.unlink(output_path)
        except:
            pass


def robust_covariance(reps, eps, tau=0.1, k=None):
    """
    reps: np array (d x n)
    returns: robust covariance matrix (d x d)
    """
    return call_julia_function("rcov", reps, eps=eps, tau=tau, k=k) / reps.shape[1]


def robust_mean(reps, eps, tau=0.1, nu=1):
    """
    reps: np array (d x n)
    returns: robust mean vector (d,)
    """
    result = call_julia_function("rmean", reps, eps=eps, tau=tau, nu=nu)
    return result.reshape(-1)


if __name__ == "__main__":
    d = 10
    n = 1000
    reps = np.random.randn(d, n)  # (d=10, n=100)
    reps[:, :150] += -1 + 2 * np.random.randn(d, 150)  # Add outliers

    # Test robust covariance
    cov_matrix = robust_covariance(reps, eps=0.1, tau=0.1, k=10)
    print(f"Covariance matrix shape: {cov_matrix.shape}")  # Should be (10, 10)
    print(f"Covariance matrix:\n{np.round(cov_matrix, decimals=2)}")

    # Test robust mean
    mean_vec = robust_mean(reps, eps=0.1, tau=0.1, nu=1)
    print(f"Mean vector shape: {mean_vec.shape}")  # Should be (10,)
    print(f"Mean vector: {np.round(mean_vec, decimals=2)}")
