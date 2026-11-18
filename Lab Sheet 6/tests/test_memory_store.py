"""Basic tests for SQLite memory storage."""

import tempfile
import unittest
from pathlib import Path

from src import memory_store


class MemoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_path = memory_store.MEMORY_DB_PATH
        memory_store.MEMORY_DB_PATH = Path(self.temp_dir.name) / "test_memory.sqlite3"

    def tearDown(self):
        memory_store.MEMORY_DB_PATH = self.original_path
        self.temp_dir.cleanup()

    def test_explicit_name_is_saved_and_found(self):
        memory_store.remember_explicit_facts("My name is Alex.")
        result = memory_store.search_memories("What is my name?")
        self.assertIn("Name: Alex", result)

    def test_course_and_study_are_kept_separately(self):
        memory_store.remember_explicit_facts("I study Data Science.")
        memory_store.remember_explicit_facts("My course is AI.")
        self.assertIn("Data Science", memory_store.search_memories("study"))
        self.assertIn("AI", memory_store.search_memories("course"))


if __name__ == "__main__":
    unittest.main()
