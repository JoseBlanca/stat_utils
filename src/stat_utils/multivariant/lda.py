"""
https://towardsdatascience.com/linear-discriminant-analysis-in-python-76b8b17817c2

https://stats.stackexchange.com/questions/82497/can-the-scaling-values-in-a-linear-discriminant-analysis-lda-be-used-to-plot-e

PCs in PCA are linear combinations of original variables that sequentially maximally
explain total variance in the multidimensional dataset. You will have as many PCs as
you do original variables. The percent of the variance the PCs explain is given by
the eigenvalues of the similarity matrix used, and the coefficient for each original
variable on each new PC is given by the eigenvectors. PCA has no assumptions about
groups. PCA is very good for seeing how multiple variables change in value across your
data (in a biplot, for example). Interpreting a PCA relies heavily on the biplot.

LDA is different for a very important reason - it creates new variables (LDs) by
maximizing variance between groups. These are still linear combinations of original
variables, but rather than explain as much variance as possible with each sequential
LD, instead they are drawn to maximize the DIFFERENCE between groups along that new
variable. Rather than a similarity matrix, LDA (and MANOVA) use a comparison matrix
of between and within groups sum of squares and cross-products. The eigenvectors of
this matrix - the coefficients that the OP was originally concerned with - describe
how much the original variables contribute to the formation of the new LDs.

For these reasons, the eigenvectors from the PCA will give you a better idea how a
variable changes in value across your data cloud, and how important it is to total
variance in your dataset, than the LDA. However, the LDA, particularly in combination
with a MANOVA, will give you a statistical test of difference in multivariate centroids
of your groups, and an estimate of error in allocation of points to their respective
groups (in a sense, multivariate effect size). In an LDA, even if a variable changes
linearly (and significantly) across groups, its coefficient on an LD may not indicate
the "scale" of that effect, and depends entirely on the other variables included in
the analysis.


https://eigenfoo.xyz/lda/
LDA will find the linear projection of your data into a lower-dimensional subspace that optimizes some measure of class separation. The dimension of this subspace is necessarily strictly less than the number of classes.

LDA is closely related to analysis of variance (ANOVA) and regression analysis, which also attempt to express one dependent variable as a linear combination of other features or measurements. However, ANOVA uses categorical independent variables and a continuous dependent variable, whereas discriminant analysis has continuous independent variables and a categorical dependent variable (i.e. the class label).

"""

import pandas

from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def do_lda(dframe, response_classes):
    # response_classes = dframe.index.to_frame(index=False).values.reshape((dframe.shape[0],))
    standarized_data = StandardScaler().fit_transform(dframe)
    lda_model = LinearDiscriminantAnalysis()
    fitted_data = lda_model.fit_transform(standarized_data, response_classes)
    res = {}

    ld_dim_names = [f"ld_{idx + 1}" for idx in range(fitted_data.shape[1])]
    res["projections"] = pandas.DataFrame(
        fitted_data, index=list(dframe.index), columns=ld_dim_names
    )
    res["var_percentages"] = pandas.Series(
        lda_model.explained_variance_ratio_ * 100, index=ld_dim_names
    )
    res["ld_coefs"] = pandas.DataFrame(
        lda_model.coef_,
        columns=dframe.columns,
        index=ld_dim_names,
    )
    return res


if __name__ == "__main__":

    import orig_data

    sources = ("aminoacids", "hormones", "physiol")
    # sources = ('hormones',)
    for condition in ["drought", "salinity"]:
        for response_variable in ("variety", "condition", "resistance"):
            print(f"Condition: {condition} Response Variable: {response_variable}")

            data = orig_data.get_data(
                remove_outliers=False,
                sources=sources,
                conditions=["control", condition],
            )

            if response_variable == "variety":
                response_classes = [
                    variety.split("_")[0]
                    for variety in data.index.to_frame(index=False)["variety"]
                ]
            elif response_variable == "resistance":
                response_classes = [
                    variety.split("_")[1]
                    for variety in data.index.to_frame(index=False)["variety"]
                ]
            elif response_variable == "condition":
                response_classes = data.index.to_frame(index=False)["condition"].values

            lda_result = do_lda(data, response_classes=response_classes)

            print("Projections")
            projections = lda_result["projections"]
            projections["response_class"] = response_classes
            projections = projections.sort_values(by=["ld_1"])
            print(projections)
            print("LD coeficients")
            print(lda_result["ld_coefs"].iloc[0, :].T.sort_values())
