import numpy

import allel


def read_vcf(path, tabix_bin="tabix", chrom=None, start=None, end=None, fields=None):

    if chrom:
        region = f"{chrom}:{start}-{end}"
    else:
        region = ""

    dict_with_arrays = allel.read_vcf(
        str(path), tabix=tabix_bin, fields=fields, region=region
    )
    return dict_with_arrays


def read_genotypes(vcf_path, chrom=None, start=None, end=None):
    dict_with_arrays = read_vcf(
        vcf_path,
        chrom=chrom,
        start=start,
        end=end,
        fields=[
            "calldata/GT",
            "samples",
            "variants/CHROM",
            "variants/POS",
            "variants/ALT",
            "variants/REF",
        ],
    )

    gts = dict_with_arrays["calldata/GT"]
    samples = dict_with_arrays["samples"]
    chroms = dict_with_arrays["variants/CHROM"]
    poss = dict_with_arrays["variants/POS"]
    alt = dict_with_arrays["variants/ALT"]
    ref = dict_with_arrays["variants/REF"]
    alleles = numpy.concatenate((ref.reshape((ref.size, 1)), alt), axis=1)

    return {
        "gts": gts,
        "samples": samples,
        "chroms": chroms,
        "poss": poss,
        "alleles": alleles,
    }


if __name__ == "__main__":
    read_genotypes(
        "/media/jose/ssd1/analyses/tomato_root_gwas/snps/tomato_genomic-20200204.working_set.vcf.gz",
        chrom="SL4.0ch01",
        start=1,
        end=200000,
    )
