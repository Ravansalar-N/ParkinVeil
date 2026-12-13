import random
import torch
import torch.nn.functional as F
from torch.optim import Optimizer


class PCGrad:
    def __init__(self, optimizer: Optimizer):
        self._optim = optimizer

    @property
    def optimizer(self):
        return self._optim

    def zero_grad(self):
        self._optim.zero_grad(set_to_none=False)

    def step(self):
        self._optim.step()

    def pc_backward(self, objectives, task_names=None, compute_metrics=True, eps=1e-12):
        """
        objectives: list of scalar losses
        task_names: list of names for logging, same length as objectives
        """

        grads, shapes = self._pack_grad(objectives)

        if len(grads) == 0:
            return {}

        num_tasks = len(grads)

        if task_names is None or len(task_names) != num_tasks:
            task_names = [f"task{i}" for i in range(num_tasks)]

        metrics = {}
        if compute_metrics and num_tasks > 1:
            # 1. Filter indices unrelated to GAN
            valid_indices = [
                i for i, name in enumerate(task_names) if "gan" not in name.lower()
            ]

            # 2. Calculate norms only for non-GAN tasks
            norms = {}
            for i in valid_indices:
                n = grads[i].norm().item()
                norms[i] = n
                metrics[f"grad/norm_{task_names[i]}"] = n

            # 3. Calculate cosine similarity and conflicts only between non-GAN tasks (such as au, id, rec)
            for idx_a in range(len(valid_indices)):
                for idx_b in range(idx_a + 1, len(valid_indices)):
                    i = valid_indices[idx_a]
                    j = valid_indices[idx_b]

                    name_i = task_names[i]
                    name_j = task_names[j]

                    norm_i = norms[i]
                    norm_j = norms[j]

                    if norm_i > eps and norm_j > eps:
                        cos_ij = F.cosine_similarity(
                            grads[i].unsqueeze(0),
                            grads[j].unsqueeze(0),
                            dim=1
                        ).item()
                    else:
                        cos_ij = 0.0

                    metrics[f"grad/cos_{name_i}_{name_j}"] = cos_ij
                    metrics[f"grad/conflict_{name_i}_{name_j}"] = 1.0 if cos_ij < 0 else 0.0
                    metrics[f"grad/norm_ratio_{name_j}_to_{name_i}"] = norm_j / (norm_i + eps)

        # Calculate and project PCGrad for all tasks so weights update correctly
        pc_grad = self._project_conflicting(grads, eps=eps)
        pc_grad = self._unflatten_grad(pc_grad, shapes)
        self._set_grad(pc_grad)

        return metrics

    def _project_conflicting(self, grads, eps=1e-12):
        pc_grads = [g.clone() for g in grads]

        for i in range(len(pc_grads)):
            order = list(range(len(pc_grads)))
            random.shuffle(order)

            for j in order:
                if i == j:
                    continue

                gij = torch.dot(pc_grads[i], grads[j])
                if gij < 0:
                    denom = grads[j].dot(grads[j]) + eps
                    pc_grads[i] = pc_grads[i] - (gij / denom) * grads[j]

        merged_grad = torch.stack(pc_grads, dim=0).mean(dim=0)
        return merged_grad

    def _pack_grad(self, objectives):
        grads = []
        shapes = None

        for loss in objectives:
            self.zero_grad()
            loss.backward(retain_graph=True)
            grad_list, shape_list = self._retrieve_grad()

            if shapes is None:
                shapes = shape_list

            flat_grad = self._flatten_grad(grad_list)
            grads.append(flat_grad)

        return grads, shapes

    def _retrieve_grad(self):
        grad_list = []
        shape_list = []

        for group in self._optim.param_groups:
            for p in group["params"]:
                shape_list.append(p.shape)
                if p.grad is None:
                    grad_list.append(torch.zeros_like(p))
                else:
                    grad_list.append(p.grad.detach().clone())

        return grad_list, shape_list

    def _flatten_grad(self, grad_list):
        return torch.cat([g.reshape(-1) for g in grad_list])

    def _unflatten_grad(self, flat_grad, shapes):
        outputs = []
        idx = 0
        for shape in shapes:
            numel = 1
            for s in shape:
                numel *= s
            outputs.append(flat_grad[idx:idx + numel].view(shape))
            idx += numel
        return outputs

    def _set_grad(self, grads):
        idx = 0
        for group in self._optim.param_groups:
            for p in group["params"]:
                p.grad = grads[idx].to(p.device)
                idx += 1
