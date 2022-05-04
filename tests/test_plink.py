from pathlib import Path
import unittest
import tempfile

from stat_utils import plink

TESTS_DIR = Path(__file__).parent
DATA_DIR = TESTS_DIR / "data"
VCF_200 = DATA_DIR / "ultimate_200_snvs.vcf"


class PlinkTests(unittest.TestCase):
    def test_create_bfiles(self):
        with tempfile.TemporaryDirectory() as out_dir:
            out_dir_path = Path(out_dir)
            out_base_path = out_dir_path / "plink"
            res = plink.create_plink_packedped_files(VCF_200, out_base_path)
            fam_path = res["out_paths"]["fam"]
            fam_fhand = fam_path.open("rt")
            fam = fam_fhand.read()
            assert fam.startswith("bgv014519")
            fam_fhand.close()


if __name__ == "__main__":
    unittest.main()
