from pathlib import Path
import unittest
import tempfile

import numpy

from stat_utils import plink

TESTS_DIR = Path(__file__).parent
DATA_DIR = TESTS_DIR / "data"
VCF_200 = DATA_DIR / "ultimate_200_snvs.vcf"


def _get_samples_from_vcf(vcf_path):
    fhand = vcf_path.open("rt")
    for line in fhand:
        if line[:2] == "##":
            continue
        samples = line[line.index("FORMAT") + 6 :].strip().split()
        break
    fhand.close()
    return samples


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

    def test_write_phenotype_file(self):
        individuals = ["ind1", "ind2", "ind3"]
        phenotypes = (1, 2, 3)
        phenotypes = dict(zip(individuals, phenotypes))
        with tempfile.NamedTemporaryFile(mode="wt") as fhand:
            plink.write_phenotype_file(phenotypes=phenotypes, fhand=fhand)
            rfhand = open(fhand.name, "rt")
            content = rfhand.read()
            rfhand.close()
            assert content.startswith("ind1\tind1\t1\n")

    def test_do_gwas(self):
        samples = _get_samples_from_vcf(VCF_200)
        phenotypes = numpy.random.normal(size=len(samples))
        phenotypes = dict(zip(samples, phenotypes))
        with tempfile.TemporaryDirectory() as out_dir:
            out_dir_path = Path(out_dir)
            out_base_path = out_dir_path / "plink"
            res = plink.create_plink_bfiles(VCF_200, out_base_path)
            bfiles_base_path = res["bfiles_base_path"]
            with tempfile.NamedTemporaryFile(
                dir=out_dir, suffix=".pheno", mode="wt"
            ) as pheno_fhand:
                plink.write_phenotype_file(phenotypes=phenotypes, fhand=pheno_fhand)
                res = plink.do_gwas(
                    bfiles_base_path=bfiles_base_path,
                    phenotypes_path=pheno_fhand.name,
                    test_type="linear",
                    out_base_path=out_base_path,
                    allow_no_covars=True,
                    variant_filters=plink.VariantFilters(),
                )

    def test_do_mds(self):
        with tempfile.TemporaryDirectory() as out_dir:
            out_dir_path = Path(out_dir)
            out_base_path = out_dir_path / "plink"
            res = plink.create_plink_bfiles(VCF_200, out_base_path)
            bfiles_base_path = res["bfiles_base_path"]
            res = plink.do_mds(
                bfiles_base_path, out_base_path, variant_filters=plink.VariantFilters()
            )
            assert res["projections"].index[0] == "bgv014519"

    def test_do_pca(self):
        with tempfile.TemporaryDirectory(prefix="pca.") as out_dir:
            out_dir_path = Path(out_dir)
            out_base_path = out_dir_path / "plink"
            res = plink.create_plink_bfiles(VCF_200, out_base_path)
            bfiles_base_path = res["bfiles_base_path"]
            res = plink.do_pca(
                bfiles_base_path,
                out_base_path,
                variant_filters=plink.VariantFilters(max_missing_rate=0.9),
            )
            assert res["projections"].index[0] == "bgv014519"

    def test_projections_as_covars(self):
        samples = _get_samples_from_vcf(VCF_200)
        phenotypes = numpy.random.normal(size=len(samples))
        phenotypes = dict(zip(samples, phenotypes))
        with tempfile.TemporaryDirectory() as out_dir:
            out_dir_path = Path(out_dir)
            out_base_path = out_dir_path / "plink"
            res = plink.create_plink_bfiles(VCF_200, out_base_path)
            bfiles_base_path = res["bfiles_base_path"]

            mds_res = plink.do_mds(bfiles_base_path, out_base_path)

            with tempfile.NamedTemporaryFile(
                dir=out_dir, suffix=".pheno", mode="wt"
            ) as pheno_fhand:
                plink.write_phenotype_file(phenotypes=phenotypes, fhand=pheno_fhand)
                with tempfile.NamedTemporaryFile(
                    dir=out_dir, suffix="covars", mode="wt"
                ) as covars_fhand:
                    plink.write_covariate_file(mds_res["projections"], covars_fhand)
                    res = plink.do_gwas(
                        bfiles_base_path=bfiles_base_path,
                        phenotypes_path=pheno_fhand.name,
                        test_type="linear",
                        out_base_path=out_base_path,
                        covars_path=covars_fhand.name,
                    )

    def test_ld_purge(self):
        with tempfile.TemporaryDirectory(prefix="ld.") as out_dir:
            out_dir_path = Path(out_dir)
            out_base_path = out_dir_path / "plink"
            res = plink.create_plink_bfiles(VCF_200, out_base_path)
            bfiles_base_path = res["bfiles_base_path"]
            with tempfile.NamedTemporaryFile(
                dir=out_dir, suffix=".out"
            ) as pruned_vars_fhand:
                plink.create_ld_indep_variants_file(
                    bfiles_base_path=bfiles_base_path,
                    variant_filters=plink.VariantFilters(),
                    out_base_path=out_base_path,
                    pruned_vars_list_path=pruned_vars_fhand.name,
                )
                res = plink.do_mds(
                    bfiles_base_path,
                    out_base_path,
                    variant_filters=plink.VariantFilters(
                        lists_of_vars_to_keep_paths=[pruned_vars_fhand.name]
                    ),
                )


if __name__ == "__main__":
    unittest.main()
