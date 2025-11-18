#include "bindings.h"
#include <torch/extension.h>

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // auto diff functions
    m.def("rasterize_sum_forward", &rasterize_forward_sum_tensor);
    m.def("rasterize_sum_backward", &rasterize_backward_sum_tensor);
    m.def("compute_sh_forward", &compute_sh_forward_tensor);
    m.def("compute_sh_backward", &compute_sh_backward_tensor);
    m.def("project_wipes_2d_forward", &project_wipes_2d_forward_tensor);
    m.def("project_wipes_2d_backward", &project_wipes_2d_backward_tensor);
    m.def("project_wipes_2d_scale_rot_forward", &project_wipes_2d_scale_rot_forward_tensor);
    m.def("project_wipes_2d_scale_rot_backward", &project_wipes_2d_scale_rot_backward_tensor);
    // utils
    m.def("compute_cov2d_bounds", &compute_cov2d_bounds_tensor);
    m.def("map_gaussian_to_intersects", &map_gaussian_to_intersects_tensor);
    m.def("get_tile_bin_edges", &get_tile_bin_edges_tensor);
}
