"""A resettable ONNX strike clock using the runtime's existing state interface."""


def attach_clock(model):
    import io
    import torch
    import onnx
    from onnx import compose
    from .kick_completion import CompletionExport, STATE_WIDTH
    graph = model.graph
    if len(graph.input) != 1 or len(graph.output) != 1 or graph.input[0].name != 'obs':
        raise ValueError('Completion wrapper requires the ordinary actor export')
    metadata = {entry.key: entry.value for entry in model.metadata_props}
    hip_index = 17 if metadata.get('kicking_foot') == 'right' else 8
    stream = io.BytesIO()
    torch.onnx.export(CompletionExport(hip_index), (torch.zeros(1, 61), torch.zeros(1, 1, STATE_WIDTH),
        torch.zeros(1, 1, STATE_WIDTH)), stream, opset_version=18, dynamo=False,
        input_names=['obs', 'h_in', 'c_in'], output_names=['conditioned_obs', 'h_out', 'c_out'])
    wrapper = compose.add_prefix(onnx.load_model_from_string(stream.getvalue()), 'completion_',
                                 rename_inputs=False, rename_outputs=False)
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name == 'obs': node.input[i] = 'conditioned_obs'
    original = list(graph.node)
    del graph.node[:]
    graph.node.extend(list(wrapper.graph.node) + original)
    graph.initializer.extend(wrapper.graph.initializer)
    del graph.input[:]
    graph.input.extend(wrapper.graph.input)
    old_output = graph.output[0].name
    if old_output != 'actions':
        graph.node.append(onnx.helper.make_node('Identity', [old_output], ['actions']))
        graph.output[0].name = 'actions'
    graph.output.extend(wrapper.graph.output[1:])
    metadata = {entry.key: entry.value for entry in model.metadata_props}
    metadata.pop('kick_window_s', None)
    metadata.update(kick_phase_clock='elapsed_control', kick_completion='swing_home_hold',
        kick_control_period_s='0.02', kick_training_horizon_s='2',
        kick_contact_deadline_s='1', kick_home_deadline_s='1',
        kick_completion_hold_s='0.02', kick_home_measure='measured_position', command_encoding='zero_padding')
    onnx.helper.set_model_props(model, metadata)
    return model


class KickPolicySession:
    """Execute historical MLP baselines and the current clocked strike contract."""
    def __init__(self, session):
        import numpy as np
        self.session = session
        inputs, outputs = session.get_inputs(), session.get_outputs()
        self.clocked = len(inputs) == 3
        metadata = session.get_modelmeta().custom_metadata_map
        self.hip_index = 17 if metadata.get('kicking_foot') == 'right' else 8
        expected_in = [('obs', [1, 61])]
        expected_out = [(outputs[0].name, [1, 14])]
        if self.clocked:
            if (metadata.get('kick_phase_clock') != 'elapsed_control'
                    or metadata.get('kick_completion') != 'swing_home_hold'):
                raise ValueError('Unknown kicking recurrent contract')
            expected_in += [('h_in', [1, 1, 5]), ('c_in', [1, 1, 5])]
            expected_out = [('actions', [1, 14]), ('h_out', [1, 1, 5]), ('c_out', [1, 1, 5])]
        for actual, expected in ((inputs, expected_in), (outputs, expected_out)):
            if [(x.name, x.shape) for x in actual] != expected or any(x.type != 'tensor(float)' for x in actual):
                raise ValueError('Invalid kicking observation/action/state interface')
        self.h = np.zeros((1, 1, 5), np.float32)
        self.c = self.h.copy()

    def reset(self):
        self.h.fill(0.)
        self.c.fill(0.)

    def act(self, observation):
        import numpy as np
        feed = {'obs': observation[None]}
        if self.clocked:
            feed.update(h_in=self.h, c_in=self.c)
        values = self.session.run(None, feed)
        if not self.clocked:
            import torch
            from mjlab_microduck.wonderduck.tasks.kick_completion import advance_completion
            self.h = advance_completion(torch.from_numpy(observation[None]),
                torch.from_numpy(self.h.reshape(1, 5)), hip_index=self.hip_index).numpy().reshape(1, 1, 5)
        if not all(np.isfinite(value).all() for value in values):
            raise ValueError('Nonfinite kicking action or clock state')
        if self.clocked:
            self.h, self.c = values[1:]
        return values[0][0]

    @property
    def completed(self):
        return bool(self.h[0, 0, 4] > .5)

    def run(self, output_names, input_feed):
        if set(input_feed) != {'obs'} or (output_names and output_names != ['actions']):
            raise ValueError('Kick session owns its clock; request only actions from obs')
        return [self.act(input_feed['obs'][0])[None]]

    def __getattr__(self, name):
        return getattr(self.session, name)
