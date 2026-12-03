"""FLUX.2 klein in the catalog: two models of one family whose folders must tell each other apart, and a repository whose
single-file copy and gallery pictures are not downloaded."""
import fnmatch
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import family_registry  # noqa: E402
import setup_catalog  # noqa: E402
import setup_flow  # noqa: E402

KLEIN = {m.id: m for m in setup_catalog.CATALOG if m.family == "flux2"}
# what the repositories hold (black-forest-labs/FLUX.2-klein-9B and -4B, read from the Hugging Face file listing)
REPO_FILES = [
    "flux-2-klein-9b.safetensors", "flux-2-klein-4b.safetensors", "editing.jpg", "others.jpg", "realism.jpg",
    "LICENSE.md", "README.md", "model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json",
    "text_encoder/model-00001-of-00004.safetensors", "tokenizer/tokenizer.json", "transformer/config.json",
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors", "transformer/diffusion_pytorch_model.safetensors",
    "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
]


class Flux2Catalog(unittest.TestCase):
    def test_both_klein_models_are_listed_as_image_models(self):
        self.assertEqual(sorted(KLEIN), ["flux2-klein-4b", "flux2-klein-9b"])
        for entry in KLEIN.values():
            self.assertEqual(entry.modality, "image")
            self.assertEqual(entry.repo.split("/")[0], "black-forest-labs")

    def test_each_folder_names_itself(self):
        """Both are Flux2KleinPipeline: without their own ids the router would call them by the family's one id."""
        ids = {entry.folder_id for entry in KLEIN.values()}
        self.assertEqual(len(ids), 2)
        for entry in KLEIN.values():
            self.assertTrue(entry.folder_id)
            with tempfile.TemporaryDirectory() as folder:
                setup_flow.run_post_install(entry, str(HERE), folder, _Quiet())
                self.assertEqual(family_registry.folder_identity(folder), (entry.folder_id, entry.name))

    def test_the_single_file_copy_and_the_gallery_are_not_downloaded(self):
        for entry in KLEIN.values():
            kept = [p for p in REPO_FILES if not any(fnmatch.fnmatch(p, pattern) for pattern in entry.exclude)]
            self.assertNotIn("flux-2-klein-9b.safetensors", kept)
            self.assertNotIn("flux-2-klein-4b.safetensors", kept)
            self.assertFalse([p for p in kept if p.endswith(".jpg")])
            for needed in ("model_index.json", "transformer/config.json", "text_encoder/config.json", "vae/config.json",
                           "tokenizer/tokenizer.json"):
                self.assertIn(needed, kept)
            self.assertTrue(any(p.startswith("transformer/") and p.endswith(".safetensors") for p in kept))

    def test_the_licence_is_stated(self):
        self.assertIn("Apache-2.0", KLEIN["flux2-klein-4b"].license_note)
        self.assertIn("Non-Commercial", KLEIN["flux2-klein-9b"].license_note)
        self.assertIn("gated", KLEIN["flux2-klein-9b"].license_note)

    def test_the_pipeline_class_resolves_to_the_family(self):
        family = family_registry.family_for_index({"_class_name": "Flux2KleinPipeline"})
        self.assertEqual(family.id, "flux2")
        self.assertEqual(family.modality, "image")
        self.assertEqual(family.engine_artifact, "flux2")

    def test_a_folder_identity_must_read_back(self):
        with tempfile.TemporaryDirectory() as folder:
            family_registry.write_folder_identity(folder, "my-model.v2", "My model")
            self.assertEqual(family_registry.folder_identity(folder), ("my-model.v2", "My model"))
            for bad in ("", "has space", "-leading", "x" * 65, "new\nline"):
                with self.assertRaises(ValueError):
                    family_registry.write_folder_identity(folder, bad)
            with self.assertRaises(ValueError):
                family_registry.write_folder_identity(folder, "fine", "n" * 81)
            self.assertEqual(family_registry.folder_identity(folder), ("my-model.v2", "My model"))


class _Quiet:
    def say(self, text=""):
        pass


if __name__ == "__main__":
    unittest.main()
