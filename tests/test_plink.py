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
            res = plink.create_plink_bfiles(VCF_200, out_base_path)
            fam_path = res["out_paths"]["fam"]
            fam_fhand = fam_path.open("rt")
            fam = fam_fhand.read()
            assert fam.startswith("bgv014519")
            fam_fhand.close()

    def test_create_phenotype_file(self):
        individuals = ["ind1", "ind2", "ind3"]
        phenotypes = (1, 2, 3)
        phenotypes = dict(zip(individuals, phenotypes))
        with tempfile.NamedTemporaryFile(mode="wt") as fhand:
            plink.create_phenotype_file(phenotypes=phenotypes, fhand=fhand)
            rfhand = open(fhand.name, "rt")
            content = rfhand.read()
            rfhand.close()
            assert content.startswith("ind1\tind1\t1\n")


if __name__ == "__main__":
    unittest.main()
