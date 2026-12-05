import numpy as np
import os
import json
import torch

FEASIBILITY_CONFIG = {
    "feasible": {
        "none": 56000,
        "n-1": 29000,
        "n-2": 20000,
        "test": {"none": 2000, "n-1": 2000, "n-2": 2000},
    },
    "approaching infeasible": {
        "none": 7200,
        "n-1": 7200,
        "n-2": 7200,
        "test": None,  # no test set for this regime
    },
    "near infeasible": {
        "none": 2000,
        "n-1": 2000,
        "n-2": 2000,
        "test": {"none": 200, "n-1": 200, "n-2": 200},
    },
}

TASK_CONFIG = {
    1.1: {"none": 54000, "n-1": 0, "n-2": 0},
    1.2: {"none": 27000, "n-1": 27000, "n-2": 0},
    1.3: {"none": 18000, "n-1": 18000, "n-2": 18000},
    2.1: {"none": 18000, "n-1": 18000, "n-2": 18000},
    2.2: {"none": 12000, "n-1": 12000, "n-2": 12000},
    2.3: {"none": 6000, "n-1": 6000, "n-2": 6000},
    3.1: {"none": 18000, "n-1": 18000, "n-2": 18000},
    3.2: {"none": 18000, "n-1": 18000, "n-2": 18000},
    3.3: {"none": 18000, "n-1": 18000, "n-2": 18000},  # can add 4.1 and 4.2 later?
}


def mean0_var1(x, mean, std):
    x = (x - mean) / std
    return x


# apply a sequence of dataset transforms
class ComposeTransforms:
    def __init__(self, transforms):
        self.transforms = [
            transform for transform in transforms if transform is not None
        ]

    def __call__(self, data):
        for transform in self.transforms:
            data = transform(data)
        return data

# resolve yaml transform specifications into a callable
# accepts a name, or a {name: ..., **kwargs} dict, or a list of those. a name maps to a factory
def resolve_dataset_transform(transform, factories):
    if transform is None or callable(transform):
        return transform

    if isinstance(transform, list):
        transforms_list = [
            resolve_dataset_transform(t, factories) for t in transform
        ]
        return ComposeTransforms(transforms_list)

    if isinstance(transform, str):
        transform = {"name": transform}
            
    kwargs = dict(transform)
    name = kwargs.pop("name")
    factory_from_name = factories[name]
    return factory_from_name(**kwargs)

def branch_perturbation_transform(sigma):
    # cast to float to work with the config
    sigma = float(sigma)
    assert sigma >= 0.0, "branch_perturbation sigma must be non-negative."

    def transform(data):
        # sigma=0 means no perturbation
        if sigma == 0.0:
            return data

        edge_type = ("bus", "branch", "bus")
        if edge_type not in data.edge_types:
            return data

        edge_attr = getattr(data[edge_type], "edge_attr", None)
        
        assert edge_attr is not None # to get rid of linter warning on .clone()
        edge_attr = edge_attr.clone()
        num_edges, num_features = edge_attr.shape
        
        # one scalar noise value per edge (shape [num_edges, 1])
        noise = torch.randn((num_edges, 1), device=edge_attr.device, dtype=edge_attr.dtype)
        # center distribution at 1
        noise_scale = torch.relu((sigma * noise) + 1)

        if num_features == 8:
            # raw PFDelta branch layout:
            # [br_r, br_x, g_fr, b_fr, g_to, b_to, tap, shift]
            # we only perturb the first 6
            edge_attr[:, 0:6] *= noise_scale
        elif num_features == 5:
            # PFNet branch layout:
            # [r, x, b_total, tau, angle]
            # we only perturb the first 3
            edge_attr[:, 0:3] *= noise_scale
        else:
            raise ValueError(
                "branch_perturbation only supports 8-column raw PFDelta edges "
                "or 5-column PFNet edges."
            )

        data[edge_type].edge_attr = edge_attr
        return data

    return transform

# keep PyG node metadata consistent after we apply a transformation that changes topology
def _sync_num_nodes_from_x(data, node_types):
    for node_type in node_types:
        if (
            node_type in data.node_types
            and getattr(data[node_type], "x", None) is not None
        ):
            data[node_type].num_nodes = data[node_type].x.size(0)


def _drop_canos_pv_to_pq(data, pv_row_idx):
    pv_to_bus = data["PV", "PV_link", "bus"].edge_index.clone()

    # find which bus this PV node sits on
    dropped_edge_cols = torch.where(pv_to_bus[0] == pv_row_idx)[0]
    bus_idx = int(pv_to_bus[1, dropped_edge_cols.item()].item())

    bus_gen = data["bus"].bus_gen.clone()
    bus_type = data["bus"].bus_type.clone()
    bus_x = data["bus"].x.clone()
    bus_y = data["bus"].y.clone()

    # for a PQ node, demand is a feature, and voltage is the target
    # extract values so we can append this bus to the PQ node list
    pq_x_row = data["bus"].bus_demand[bus_idx].clone()
    pq_y_row = data["bus"].bus_voltages[bus_idx].clone()

    # zero out generation
    bus_gen[bus_idx] = torch.zeros_like(bus_gen[bus_idx])
    
    # reclassify bus from PV (2) to PQ (1)
    bus_type[bus_idx] = 1
    
    # overwrite features and targets to match PQ
    bus_x[bus_idx] = pq_x_row
    bus_y[bus_idx] = pq_y_row

    data["bus"].bus_gen = bus_gen
    data["bus"].bus_type = bus_type
    data["bus"].x = bus_x
    data["bus"].y = bus_y

    # --- drop pv node ----
    # make a boolean mask that selects every PV node *except* the one being dropped.
    keep_mask = torch.ones(
        data["PV"].x.size(0), dtype=torch.bool, device=pv_to_bus.device
    )
    keep_mask[pv_row_idx] = False

    # remove the dropped PV node from every PV node level tensor.
    data["PV"].x = data["PV"].x[keep_mask].clone()
    data["PV"].y = data["PV"].y[keep_mask].clone()
    data["PV"].generation = data["PV"].generation[keep_mask].clone()
    data["PV"].demand = data["PV"].demand[keep_mask].clone()
    
    # num_nodes must stay consistent with the actual row count.
    data["PV"].num_nodes = data["PV"].x.size(0)

    # --- update pv -> bus ---
    # mask out the PV node/edge we dropped
    new_pv_to_bus = pv_to_bus[:, keep_mask].clone()
    # since data["PV"].x lost row `pv_row_idx`, all PV indices after it have to shift down by 1
    new_pv_to_bus[0, new_pv_to_bus[0] > pv_row_idx] -= 1

    data["PV", "PV_link", "bus"].edge_index = new_pv_to_bus
    data["bus", "PV_link", "PV"].edge_index = new_pv_to_bus.flip(0)

    # --- append converted bus as a new pq node ---
    data["PQ"].x = torch.cat([data["PQ"].x.clone(), pq_x_row.unsqueeze(0)], dim=0)
    data["PQ"].y = torch.cat([data["PQ"].y.clone(), pq_y_row.unsqueeze(0)], dim=0)
    data["PQ"].num_nodes = data["PQ"].x.size(0)

    # --- update pq -> bus ---
    # add newly converted bus to the PQ -> bus edge_index
    pq_to_bus: torch.Tensor = data["PQ", "PQ_link", "bus"].edge_index.clone()
    # -1 because we are running this after we already appended the node
    new_pq_idx = data["PQ"].x.size(0) - 1

    new_pq_edge = pq_to_bus.new_tensor([[new_pq_idx], [bus_idx]])

    # append the converted bus index to the existing PQ bus targets.
    new_pq_to_bus = torch.cat([pq_to_bus, new_pq_edge], dim=1)

    data["PQ", "PQ_link", "bus"].edge_index = new_pq_to_bus
    data["bus", "PQ_link", "PQ"].edge_index = new_pq_to_bus.flip(0)

def _drop_pfnet_generator(data, gen_row_idx):

    generation = data["gen"].generation.clone()
    limits = data["gen"].limits.clone()
    slack_gen = data["gen"].slack_gen.clone()
    gen_to_bus = data["gen", "gen_link", "bus"].edge_index.clone()
    bus_gen = data["bus"].bus_gen.clone()
    bus_type = data["bus"].bus_type.clone()

    # identify which bus this generator sits on
    dropped_bus_idx = int(gen_to_bus[1, gen_row_idx].item())
    # and subtract output from the bus total
    bus_gen[dropped_bus_idx] = bus_gen[dropped_bus_idx] - generation[gen_row_idx]

    keep_mask = torch.ones(
        generation.size(0), dtype=torch.bool, device=generation.device
    )
    keep_mask[gen_row_idx] = False

    generation = generation[keep_mask]
    limits = limits[keep_mask]
    slack_gen = slack_gen[keep_mask]
    gen_bus_idx = gen_to_bus[1, keep_mask]

    # if no non-slack generator remains on this bus, it can no longer regulate voltage
    # and must be reclassified from PV (2) to PQ (1).
    if int(bus_type[dropped_bus_idx].item()) == 2:
        still_has_non_slack = ((gen_bus_idx == dropped_bus_idx) & (~slack_gen)).any()
        if not bool(still_has_non_slack.item()):
            bus_type[dropped_bus_idx] = 1

    data["bus"].bus_gen = bus_gen
    data["bus"].bus_type = bus_type
    data["gen"].generation = generation
    data["gen"].limits = limits
    data["gen"].slack_gen = slack_gen
    data["gen"].num_nodes = generation.size(0)

    new_gen_to_bus = gen_to_bus[:, keep_mask].clone()
    
    # since data["gen"] lost row gen_row_idx, all generator indices after it have to shift down by 1
    new_gen_to_bus[0, new_gen_to_bus[0] > gen_row_idx] -= 1

    data["gen", "gen_link", "bus"].edge_index = new_gen_to_bus
    if ("bus", "gen_link", "gen") in data.edge_types:
        data["bus", "gen_link", "gen"].edge_index = new_gen_to_bus.flip(0)


# after all outages, if any PFNet generator was dropped, it may mean we need to change bus types
# (PV -> PQ), so we must rebuild bus.x and bus.y from scratch to reflect the new topology
def _rebuild_pfnet_bus_xy(data):
    x_pfnet = []
    y_pfnet = []
    
    for bus_idx in range(data["bus"].bus_type.size(0)):
        bus_type = int(data["bus"].bus_type[bus_idx].item())
        
        pg, qg = data["bus"].bus_gen[bus_idx]
        pd, qd = data["bus"].bus_demand[bus_idx]
        va, vm = data["bus"].bus_voltages[bus_idx]
        gs, bs = data["bus"].shunt[bus_idx]

        one_hot = torch.zeros(
            4,
            dtype=data["bus"].bus_gen.dtype,
            device=data["bus"].bus_gen.device,
        )
        one_hot[bus_type - 1] = 1

        # PQ: model must predict vm and va
        if bus_type == 1:
            # mask them as 1 (predict), rest are 0 (given)
            pred_mask = torch.tensor(
                [1, 1, 0, 0, 0, 0],
                dtype=data["bus"].bus_gen.dtype,
                device=data["bus"].bus_gen.device,
            )
            
            y = torch.stack([vm, va, pd, qd, gs, bs])
        # PV bus
        elif bus_type == 2:
            pred_mask = torch.tensor(
                [0, 1, 0, 1, 0, 0],
                dtype=data["bus"].bus_gen.dtype,
                device=data["bus"].bus_gen.device,
            )
            y = torch.stack([vm, va, pg - pd, qg - qd, gs, bs])
        # slack bus
        else:
            pred_mask = torch.tensor(
                [0, 0, 1, 1, 0, 0],
                dtype=data["bus"].bus_gen.dtype,
                device=data["bus"].bus_gen.device,
            )
            y = torch.stack([vm, va, pg - pd, qg - qd, gs, bs])

        # input x = [one_hot (4) | known_values (6) | pred_mask (6)].
        # known values are zeroed out at prediction positions
        x_pfnet.append(torch.cat([one_hot, y * (1 - pred_mask).float(), pred_mask]))
        y_pfnet.append(y)

    data["bus"].x = torch.stack(x_pfnet)
    data["bus"].y = torch.stack(y_pfnet)


def _drop_line(data, chosen_idx):
    store = data["bus", "branch", "bus"]
    num_edges = store.edge_index.size(1)

    keep_mask = torch.ones(
        num_edges,
        dtype=torch.bool,
        device=store.edge_index.device,
    )
    keep_mask[chosen_idx] = False

    # remove the edge from the topology.
    store.edge_index = store.edge_index[:, keep_mask]

    # remove corresponding rows from every edge tensor
    if getattr(store, "edge_attr", None) is not None:
        store.edge_attr = store.edge_attr[keep_mask].clone()
    if getattr(store, "edge_label", None) is not None:
        store.edge_label = store.edge_label[keep_mask].clone()
    if getattr(store, "edge_limits", None) is not None:
        store.edge_limits = store.edge_limits[keep_mask].clone()


def contingency_dropout_transform(count, types):
    count = int(count)

    # allows callers to pass a single string like "line" instead of ["line"].
    if isinstance(types, str):
        types = [types]

    def transform(data):
        if count == 0:
            return data

        # `count` independent outages, one at a time.
        for _ in range(count):
            
            # NOTE: we assume both "line" and "generator" are specified as things to drop in the config
            drop_line: bool = torch.randint(0, 2, (1,)).item() == 0

            is_canos_graph = all(
                node_type in data.node_types for node_type in ("PV", "PQ", "slack")
            )
            if is_canos_graph:
                _sync_num_nodes_from_x(data, ("bus", "PV", "PQ", "slack"))

            # we are dropping a line
            if drop_line:
                # see assumption above
                assert "line" in types
                assert ("bus", "branch", "bus") in data.edge_types
                num_edges = data["bus", "branch", "bus"].edge_index.size(1)
                assert num_edges > 0

                chosen_idx: int = int(torch.randint(0, num_edges, (1,)).item())
                _drop_line(data, chosen_idx)

            # we are dropping a generator
            else:
                # see assumption above
                assert "generator" in types

                # --- dropping canos generator ---
                if is_canos_graph:
                    # every PV node is a droppable generator; slack is protected implicitly because it lives in a different node type
                    num_pv_nodes = data["PV"].x.size(0)
                    assert num_pv_nodes > 0
                    chosen_idx = int(torch.randint(0, num_pv_nodes, (1,)).item())

                    _drop_canos_pv_to_pq(data, chosen_idx)

                # --- dropping pfnet generator ---
                else:
                    # old code to check if pfnet; should be covered with earlier flag regardless
                    assert ("gen", "gen_link", "bus") in data.edge_types and hasattr(
                        data["gen"], "slack_gen"
                    )

                    # we can only drop non-slack generators; the slack bus must stay to
                    # absorb power imbalance
                    
                    # [T, T, F, T]
                    non_slack_mask: torch.Tensor = ~data["gen"].slack_gen
                    
                    # get all the indices of non-slack generators: tensor([0, 1, 3])
                    candidate_positions = non_slack_mask.nonzero(as_tuple=True)[0]

                    num_candidates: int = int(non_slack_mask.sum().item())
                    assert num_candidates > 0

                    chosen_pos: int = int(torch.randint(0, num_candidates, (1,)).item())
                    chosen_idx: int = int(candidate_positions[chosen_pos].item())

                    _drop_pfnet_generator(data, chosen_idx)
                    _rebuild_pfnet_bus_xy(data)

        return data

    return transform


def create_train_test_mapping_json(
    case_name,
    seed=11,
    feasibility_setting="just feasible",
    root_dir="data/pfdelta_data/",
):
    """ """
    feasibility_config = FEASIBILITY_CONFIG[feasibility_setting]
    root = os.path.join(root_dir, case_name)

    for grid_type in ["none", "n-1", "n-2"]:
        num_samples = feasibility_config[grid_type]
        indices = np.arange(num_samples)
        np.random.seed(seed)
        np.random.shuffle(indices)
        shuffle_path = os.path.join(root, grid_type, "raw_shuffle.json")
        mappings = {int(i): int(j) for i, j in enumerate(indices)}
        with open(shuffle_path, "w") as f:
            json.dump(mappings, f, indent=3)


def canos_pf_data_mean0_var1(stats, data):
    means = stats["mean"]
    stds = stats["std"]

    def exception_transform(x, mean, std):
        r"""Transforms every value to mean 0, var 1 unless std is 0, in which
        case the value is just transformed to 0."""
        ones_std = std == 0.0
        std[ones_std] = 1.0
        x = mean0_var1(x, mean, std)
        return x

    values_to_change = [("bus", "x"), ("PV", "x"), ("PQ", "x"), ("slack", "x")]

    for dtype, entry in values_to_change:
        mean = means[dtype][entry]
        std = stds[dtype][entry]
        x = data[dtype][entry]
        data[dtype][entry] = exception_transform(x, mean, std)

    return data


def pfnet_data_mean0_var1(stats, data):
    means = stats["mean"]
    stds = stats["std"]
    eps = 1e-7

    # x_mean = means["bus"]["x"] # shape [6]
    # x_std = stds["bus"]["x"] + eps # shape [6]
    # x_cont = data["bus"]["x"][:, 4:10]
    # data["bus"]["x"][:, 4:10] = (x_cont - x_mean) / x_std

    y_mean = means["bus"]["y"]  # shape [6]
    y_std = stds["bus"]["y"] + eps  # shape [6]
    y_cont = data["bus"]["y"]
    data["bus"]["y"] = (y_cont - y_mean) / y_std

    edge_mean = means[("bus", "branch", "bus")]["edge_attr"]
    edge_std = stds[("bus", "branch", "bus")]["edge_attr"] + eps
    edge_attr = data[("bus", "branch", "bus")]["edge_attr"]
    data[("bus", "branch", "bus")].edge_attr = (edge_attr - edge_mean) / edge_std

    data["case_name"] = stats["casename"]

    return data


def canos_pf_slack_mean0_var1(stats, data):
    means = stats["mean"]
    stds = stats["std"]

    def exception_transform(x, mean, std):
        r"""Transforms every value to mean 0, var 1 unless std is 0, in which
        case the value is just transformed to 0."""
        ones_std = std == 0.0
        std[ones_std] = 1.0
        x = mean0_var1(x, mean, std)
        return x

    values_to_change = [("slack", "y")]

    for dtype, entry in values_to_change:
        mean = means[dtype][entry]
        std = stds[dtype][entry]
        x = data[dtype][entry]
        data[dtype][entry] = exception_transform(x, mean, std)

    return data


if __name__ == "__main__":
    # create_train_test_mapping_json("case14_seeds", seed=11, feasibility_setting="just feasible", root_dir="data/pfdelta_data/")
    create_train_test_mapping_json(
        "case118_seeds",
        seed=11,
        feasibility_setting="feasible",
        root_dir="data/pfdelta_data/",
    )
