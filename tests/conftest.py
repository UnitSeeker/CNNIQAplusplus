"""
Shared pytest fixtures for the IQA PyTorch project.
"""
import pytest
import tempfile
import shutil
import os
from pathlib import Path
from unittest.mock import Mock, patch
import numpy as np
import torch
from PIL import Image


@pytest.fixture
def temp_dir():
    """Create a temporary directory that is cleaned up after the test."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def sample_image():
    """Create a sample PIL Image for testing."""
    # Create a simple 32x32 grayscale image
    image_array = np.random.randint(0, 256, (32, 32), dtype=np.uint8)
    return Image.fromarray(image_array, mode='L')


@pytest.fixture
def sample_image_path(temp_dir, sample_image):
    """Save a sample image to a temporary file and return the path."""
    image_path = temp_dir / "sample_image.png"
    sample_image.save(image_path)
    return str(image_path)


@pytest.fixture
def mock_config():
    """Mock configuration object for testing."""
    return {
        'batch_size': 32,
        'patch_size': 32,
        'stride': 32,
        'learning_rate': 0.001,
        'epochs': 10,
        'dataset_path': '/path/to/dataset',
        'train_index': [1, 2, 3, 4, 5],
        'test_index': [6, 7, 8, 9, 10]
    }


@pytest.fixture
def sample_tensor():
    """Create a sample PyTorch tensor for testing."""
    return torch.randn(1, 1, 32, 32)


@pytest.fixture
def mock_dataset():
    """Mock dataset for testing."""
    mock_data = Mock()
    mock_data.__len__ = Mock(return_value=100)
    mock_data.__getitem__ = Mock(return_value=(torch.randn(1, 32, 32), torch.tensor([5.0]), torch.tensor([1])))
    return mock_data


@pytest.fixture
def mock_dataloader(mock_dataset):
    """Mock DataLoader for testing."""
    from torch.utils.data import DataLoader
    return DataLoader(mock_dataset, batch_size=16, shuffle=False)


@pytest.fixture
def sample_patches():
    """Create sample image patches for testing."""
    # Create a batch of 4 patches, each 1x32x32
    return torch.randn(4, 1, 32, 32)


@pytest.fixture
def sample_labels():
    """Create sample quality and distortion labels for testing."""
    quality_scores = torch.tensor([7.5, 6.2, 8.1, 5.9])
    distortion_types = torch.tensor([0, 1, 2, 3])  # Different distortion types
    return quality_scores, distortion_types


@pytest.fixture
def mock_cuda():
    """Mock CUDA availability for testing."""
    with patch('torch.cuda.is_available', return_value=False):
        yield


@pytest.fixture
def mock_h5py_file(temp_dir):
    """Create a mock HDF5 file for testing."""
    import h5py
    h5_path = temp_dir / "test_data.mat"
    
    with h5py.File(h5_path, 'w') as f:
        # Create sample data structure similar to LIVE dataset
        f.create_dataset('refnames_all', data=[b'img1.bmp', b'img2.bmp', b'img3.bmp'])
        f.create_dataset('dmos_new', data=[5.5, 6.2, 7.8])
        f.create_dataset('orgs', data=[1, 1, 2])  # Original image indices
        f.create_dataset('gndtruth', data=[1, 2, 3])  # Distortion types
    
    return str(h5_path)


@pytest.fixture
def mock_yaml_config(temp_dir):
    """Create a mock YAML configuration file."""
    import yaml
    
    config_data = {
        'dataset': 'LIVE',
        'batch_size': 32,
        'patch_size': 32,
        'stride': 32,
        'lr': 0.001,
        'weight_decay': 1e-4,
        'epochs': 100,
        'train_test_num': 10,
        'dataset_path': '/path/to/dataset'
    }
    
    config_path = temp_dir / "test_config.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(config_data, f)
    
    return str(config_path)


@pytest.fixture(autouse=True)
def set_random_seeds():
    """Set random seeds for reproducible testing."""
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)