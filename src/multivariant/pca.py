import operator

import pandas

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

import plot


def do_pca(dframe, num_dims=None):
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


def plot_scatter_in_axes(
    dframe,
    axes,
    add_legend=None,
    legend_label_mapper_funct=None,
    color_mapping=None,
    marker_mapping=None,
    add_point_labels=False,
):

    index_values = dframe.index
    do_several_scatters = False
    if color_mapping is None:
        colors = [None] * dframe.shape[0]
    else:
        colors = [color_mapping[key] for key in index_values]
        do_several_scatters = True

    if marker_mapping is None:
        markers = [None] * dframe.shape[0]
    else:
        do_several_scatters = True
        markers = [marker_mapping[key] for key in index_values]

    if do_several_scatters:
        scatters_to_plot = []
        for color, marker in set(zip(colors, markers)):
            mask = [
                color_for_one_row == color and marker_for_one_row == marker
                for color_for_one_row, marker_for_one_row in zip(colors, markers)
            ]

            label_for_one_row_with_this_mask = dframe.loc[mask, :].index[0]

            if legend_label_mapper_funct:
                label_for_one_row_with_this_mask = legend_label_mapper_funct(
                    label_for_one_row_with_this_mask
                )
            scatters_to_plot.append(
                {
                    "mask": mask,
                    "color": color,
                    "marker": marker,
                    "label": label_for_one_row_with_this_mask,
                }
            )
        if add_legend is None:
            add_legend = True
    else:
        scatters_to_plot = [
            {"mask": None, "color": None, "marker": "o", "label": "all"}
        ]

    x_values = dframe.iloc[:, 0]
    y_values = dframe.iloc[:, 1]

    for scatter_to_plot in scatters_to_plot:
        mask = scatter_to_plot["mask"]
        if mask is not None:
            this_x_values = x_values[mask]
            this_y_values = y_values[mask]
        axes.scatter(
            this_x_values,
            this_y_values,
            c=scatter_to_plot["color"],
            marker=scatter_to_plot["marker"],
            label=scatter_to_plot["label"],
        )

    if add_point_labels:
        point_labels = dframe.index
        if isinstance(point_labels[0], (list, tuple)):
            point_labels = list(map(lambda x: "-".join(map(str, x)), point_labels))
        else:
            point_labels = list(map(str, point_labels))
        for x_value, y_value, label in zip(x_values, y_values, point_labels):
            axes.annotate(label, (x_value, y_value))

    if add_legend:
        axes.legend()


def _plot_loadings(axes, princomps):

    width = 0.001
    for param, param_components in princomps.iteritems():
        x = param_components[0]
        y = param_components[1]
        axes.arrow(x=0, y=0, dx=x, dy=y, head_width=5 * width, head_length=2 * width)
        axes.annotate(param, xy=(x, y))


def plot_pca(
    pca_result,
    projections_plot_path,
    add_point_labels=False,
    legend_label_mapper_funct=None,
    color_mapping=None,
    marker_mapping=None,
    add_legend=None,
):
    projections = pca_result["projections"].iloc[:, :2]
    var_percentages = pca_result["var_percentages"].iloc[:2]
    princomps = pca_result["princomps"].iloc[:2, :]

    fig = plot.FigureWithSeveralAxes(fig_size=(8, 15), n_rows=2, n_cols=1)
    proj_axes = fig.get_axes(0, 0)

    plot_scatter_in_axes(
        projections,
        axes=proj_axes,
        add_legend=add_legend,
        legend_label_mapper_funct=legend_label_mapper_funct,
        color_mapping=color_mapping,
        marker_mapping=marker_mapping,
        add_point_labels=add_point_labels,
    )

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
