"""Unit tests for build_index module."""

import pytest
from pathlib import Path
from PIL import Image
import tempfile
import os
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from imagedetective.scripts.build_index import get_all_images, load_images


class TestGetAllImages:
    """Test get_all_images function."""

    def test_find_images_in_folder(self, tmp_path):
        """Test that it finds all supported image types."""
        # Create test images
        (tmp_path / "test1.jpg").touch()
        (tmp_path / "test2.png").touch()
        (tmp_path / "test3.JPG").touch()  # uppercase extension
        (tmp_path / "test4.jpeg").touch()
        (tmp_path / "not_an_image.txt").touch()  # should be ignored
        
        result = get_all_images(tmp_path)
        
        assert len(result) == 4
        assert all(p.suffix.lower() in [".jpg", ".png", ".jpeg"] for p in result)

    def test_recursive_search(self, tmp_path):
        """Test that it searches subfolders."""
        subfolder = tmp_path / "subfolder"
        subfolder.mkdir()
        (tmp_path / "root.jpg").touch()
        (subfolder / "nested.jpg").touch()
        
        result = get_all_images(tmp_path)
        
        assert len(result) == 2

    def test_no_images(self, tmp_path):
        """Test with no images in folder."""
        (tmp_path / "only_text.txt").touch()
        
        result = get_all_images(tmp_path)
        
        assert len(result) == 0

    def test_removes_duplicates(self, tmp_path):
        """Test that duplicate paths are removed."""
        (tmp_path / "test.jpg").touch()
        
        result = get_all_images(tmp_path)
        
        # Should not have duplicates
        assert len(result) == len(set(result))


class TestLoadImages:
    """Test load_images function."""

    def test_load_valid_images(self, tmp_path):
        """Test loading valid image files."""
        # Create actual test images
        img_paths = []
        for i in range(3):
            img = Image.new('RGB', (10, 10), color=(i * 80, i * 80, i * 80))
            path = tmp_path / f"test_{i}.png"
            img.save(path)
            img_paths.append(path)
        
        images, valid_paths = load_images(img_paths)
        
        assert len(images) == 3
        assert len(valid_paths) == 3
        assert all(isinstance(img, Image.Image) for img in images)

    def test_max_images_limit(self, tmp_path):
        """Test the max_images parameter."""
        img_paths = []
        for i in range(5):
            img = Image.new('RGB', (10, 10))
            path = tmp_path / f"test_{i}.png"
            img.save(path)
            img_paths.append(path)
        
        images, valid_paths = load_images(img_paths, max_images=2)
        
        assert len(images) == 2
        assert len(valid_paths) == 2

    def test_skip_invalid_files(self, tmp_path):
        """Test that invalid files are skipped with error message."""
        valid_img = Image.new('RGB', (10, 10))
        valid_path = tmp_path / "valid.png"
        valid_img.save(valid_path)
        
        invalid_path = tmp_path / "invalid.jpg"
        invalid_path.write_text("not a real image")
        
        # Capture output
        import io
        import sys
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        
        images, valid_paths = load_images([valid_path, invalid_path])
        
        output = sys.stdout.getvalue()
        sys.stdout = old_stdout
        
        assert len(images) == 1
        assert len(valid_paths) == 1
        assert "skipping" in output.lower()

    def test_empty_list(self, tmp_path):
        """Test with empty image list."""
        images, valid_paths = load_images([])
        
        assert len(images) == 0
        assert len(valid_paths) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
