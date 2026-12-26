# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
# AscendMTPSpeculator layers the shared Ascend draft loop
# (AscendTargetDependentARSpeculator) on upstream MTPSpeculator. All MLA-specific
# handling lives in the base, gated by is_mla.
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator


class AscendMTPSpeculator(AscendTargetDependentARSpeculator, MTPSpeculator):
    """Ascend MTP speculator (MLA draft). All MLA handling is in the base
    (AscendTargetDependentARSpeculator)"""

    def load_model(self,target_model):
        super().load_model(target_model)
        if __import__("os").getenv("VLLM_QWEN4_HALF_HEAD")=="1":
            from vllm_ascend.models.qwen4_exp.wy.vocab import bind
            bind(self)

    def sample_draft(self,hidden_states,sample_src_positions,idx_mapping,temperature,seeds,
                     draft_step,draft_logits,spec_step_idx=0,num_steps=1):
        if hasattr(self,"_wy_head") and draft_logits is None and self.acceptance_estimator is None:
            from vllm_ascend.models.qwen4_exp.wy.vocab import sample
            return sample(self,hidden_states)
        return super().sample_draft(hidden_states,sample_src_positions,idx_mapping,temperature,
                                    seeds,draft_step,draft_logits,spec_step_idx,num_steps)
