"""Shared pytest fixtures and configuration."""

import os
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, MagicMock
import pytest


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def mock_tokenizer():
    """Mock tokenizer for testing without loading actual model."""
    tokenizer = Mock()
    tokenizer.from_pretrained.return_value = tokenizer
    tokenizer.batch_decode.return_value = ["test response"]
    tokenizer.eos_token_id = 1
    tokenizer.return_value = Mock(input_ids="mock_input_ids", to=Mock(return_value=Mock(input_ids="mock_input_ids")))
    return tokenizer


@pytest.fixture
def mock_model():
    """Mock model for testing without loading actual model."""
    model = Mock()
    model.from_pretrained.return_value = model
    model.generate.return_value = "mock_generated_ids"
    model.eval.return_value = None
    return model


@pytest.fixture
def mock_torch():
    """Mock torch functionality."""
    torch_mock = Mock()
    torch_mock.cuda.is_available.return_value = False
    torch_mock.float16 = "float16"
    return torch_mock


@pytest.fixture
def sample_args():
    """Sample argument configuration for testing."""
    args = Mock()
    args.model_name_or_path = "test_model"
    args.max_new_tokens = 100
    args.do_sample = True
    args.temperature = 0.7
    args.top_k = 50
    args.top_p = 0.9
    args.num_beams = 1
    args.num_beam_groups = 1
    args.repetition_penalty = 1.0
    args.max_round = 5
    return args


@pytest.fixture
def mock_config():
    """Mock configuration for various test scenarios."""
    config = {
        "model_path": "test/model/path",
        "device": "cpu",
        "max_tokens": 512,
        "temperature": 0.1
    }
    return config


@pytest.fixture(scope="session")
def test_data_dir():
    """Path to test data directory."""
    return Path(__file__).parent / "data"


@pytest.fixture
def capture_stdout(monkeypatch):
    """Fixture to capture stdout for testing print statements."""
    import io
    import sys
    
    captured_output = io.StringIO()
    monkeypatch.setattr(sys, 'stdout', captured_output)
    return captured_output


@pytest.fixture
def mock_input(monkeypatch):
    """Mock input function for interactive testing."""
    inputs = []
    
    def mock_input_func(prompt=""):
        if inputs:
            return inputs.pop(0)
        return "/clear"
    
    monkeypatch.setattr("builtins.input", mock_input_func)
    return inputs


@pytest.fixture
def clean_environment(monkeypatch):
    """Clean environment variables for testing."""
    test_env = {}
    for key in os.environ:
        if not key.startswith("PYTEST"):
            monkeypatch.delenv(key, raising=False)
    return test_env