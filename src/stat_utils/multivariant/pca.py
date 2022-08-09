import operator

import pandas

import seaborn

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from .. import plot


def do_pca(dframe, num_dims=None, standarize=True):

    if standarize:
        standarized_data = StandardScaler().fit_transform(dframe)

    pca = PCA(n_components=num_dims)
    principal_components = pca.fit_transform(standarized_data)
    result = {}
    old_dimensions = list(dframe.columns)
    new_dimensions = [f"dim_{idx + 1}" for idx in range(principal_components.shape[1])]
    result["projections"] = pandas.DataFrame(
        principal_components, index=list(dframe.index), columns=new_dimensions
    )
    result["var_percentages"] = pandas.Series(
        pca.explained_variance_ratio_ * 100, index=new_dimensions
    )
    result["princomps"] = pandas.DataFrame(
        pca.components_, index=new_dimensions, columns=old_dimensions
    )
    return result


def _plot_loadings(axes, princomps):

    width = 0.001
    for param, param_components in princomps.iteritems():
        x = param_components[0]
        y = param_components[1]
        axes.arrow(x=0, y=0, dx=x, dy=y, head_width=5 * width, head_length=2 * width)
        axes.annotate(param, xy=(x, y))


def plot_scatter_in_axes(
    x_values, y_values, axes, add_legend=None, colors=None, palette=None
):

    kwargs = {}
    if palette is not None:
        kwargs["palette"] = palette
    legend = "auto" if add_legend else False
    seaborn.scatterplot(
        x=x_values,
        y=y_values,
        ax=axes,
        hue=colors,
        legend=legend,
        **kwargs,
        alpha=0.5,
    )


def plot_pca(
    pca_result,
    projections_plot_path,
    color_mapping=None,
    add_legend=None,
    write_sample_names=False,
    palette=None,
):
    projections = pca_result["projections"].iloc[:, :2]
    var_percentages = pca_result["var_percentages"].iloc[:2]
    princomps = pca_result["princomps"].iloc[:2, :]

    fig = plot.FigureWithSeveralAxes(fig_size=(8, 15), n_rows=2, n_cols=1)
    proj_axes = fig.get_axes(0, 0)

    x_values = projections.iloc[:, 0]
    y_values = projections.iloc[:, 1]
    if color_mapping is None:
        colors = None
    else:
        colors = [color_mapping[name] for name in projections.index]
    plot_scatter_in_axes(
        x_values,
        y_values,
        axes=proj_axes,
        add_legend=add_legend,
        colors=colors,
        palette=palette,
    )

    if write_sample_names:
        for sample, x, y in zip(projections.index, x_values, y_values):
            proj_axes.annotate(sample, xy=(x, y))

    proj_axes.set_xlabel(f"dim1 ({var_percentages[0]:.3g}%)")
    proj_axes.set_ylabel(f"dim2 ({var_percentages[1]:.3g}%)")

    loading_axes = fig.get_axes(1, 0)
    _plot_loadings(loading_axes, princomps)

    fig.save_fig(projections_plot_path)


class MappingWrapper:
    def __init__(self, mapping, key_funct):
        self.key_funct = key_funct
        self.mapping = mapping

    def __getitem__(self, key):
        return self.mapping[self.key_funct(key)]


if __name__ == "__main__":
    import orig_data

    # data = orig_data.get_data(grouped_by=['variety', 'condition'])

    import config
    import colors

    pca_dir = config.PCA_DIR
    pca_dir.mkdir(exist_ok=True)

    color_mapping = MappingWrapper(
        key_funct=operator.itemgetter(1), mapping=colors.CONDITION_COLORS
    )
    legend_label_mapper_funct = lambda x: " ".join([x[0], x[1]])
    marker_mapping = MappingWrapper(
        mapping=colors.VARIETY_MARKERS, key_funct=operator.itemgetter(0)
    )

    sources = [
        ("aminoacids",),
        ("hormones",),
        ("physiol",),
        ("aminoacids", "hormones", "physiol"),
    ]
    for condition in ["drought", "salinity"]:
        for source in sources:
            this_pca_dir = pca_dir / condition
            this_pca_dir.mkdir(exist_ok=True)

            source_str = "_".join(source)

            projections_plot_path = this_pca_dir / f"projections_{source_str}.svg"
            data = orig_data.get_data(
                remove_outliers=False, sources=source, conditions=["control", condition]
            )
            pca_result = do_pca(data)
            plot_pca(
                pca_result,
                projections_plot_path,
                color_mapping=color_mapping,
                legend_label_mapper_funct=legend_label_mapper_funct,
                marker_mapping=marker_mapping,
                add_point_labels=False,
                add_legend=True,
            )
