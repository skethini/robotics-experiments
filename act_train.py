"""lerobot-train for ACT, with a vision backbone that can learn from scratch.

ACT builds its ResNet with frozen batch norm, which only works with pretrained statistics: without
them every norm layer is an identity. Setting ACT_SCRATCH_VISION=1 swaps in group norm instead.
Anything that loads such a checkpoint must call use_group_norm() first, or the weights will not fit.

ACT_FIRST_EPISODES=50 and ACT_FIRST_SHARE=0.4 draw 40% of the training frames from the first 50 episodes
(the real demos in a real + sim mix), however few they are. Without them every frame is equally likely.
"""

import os

from torch import nn


def use_group_norm() -> None:
    from lerobot.policies.act import modeling_act

    modeling_act.FrozenBatchNorm2d = lambda channels: nn.GroupNorm(channels // 16, channels)


def weight_first_episodes(episodes: int, share: float) -> None:
    import torch
    from lerobot.datasets.sampler import EpisodeAwareSampler
    from lerobot.scripts import lerobot_train

    class MixSampler(EpisodeAwareSampler):
        def _iter_epoch(self, epoch, start):
            if not self.shuffle:
                yield from super()._iter_epoch(epoch, start)
                return
            split, rng = int(self._cum_lengths[episodes - 1]), self._epoch_generator(epoch)
            first = torch.rand(self._num_frames, generator=rng) < share
            order = torch.where(first, torch.randint(0, split, (self._num_frames,), generator=rng),
                                torch.randint(split, self._num_frames, (self._num_frames,), generator=rng))
            for k in range(start, self._num_frames):
                yield self._frame_index(int(order[k]))

    lerobot_train.EpisodeAwareSampler = MixSampler
    print(f"Sampling {share:.0%} of frames from the first {episodes} episodes", flush=True)


if __name__ == "__main__":
    if os.environ.get("ACT_SCRATCH_VISION") == "1":
        use_group_norm()
    if os.environ.get("ACT_FIRST_EPISODES"):
        weight_first_episodes(int(os.environ["ACT_FIRST_EPISODES"]), float(os.environ["ACT_FIRST_SHARE"]))
    from lerobot.scripts.lerobot_train import main

    main()
