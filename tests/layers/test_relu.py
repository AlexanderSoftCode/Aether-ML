import tests.base_case as base_case
from aether.layers.activations import ReLU


class TestReLU(base_case.AetherBaseLayerTestCase):
    def setUp(self):
        super().setUp()
        self.layer = self.make_built_layer(
            ReLU, input_shape=(3,)
        )

    def test_forward_pass(self):
        """Verify that the layer correctly outputs max(0, x) and does not cache during inference."""

        # Setup input with negative, zero, and positive values
        inputs = self.xp.array([
            [-3.0, -1.0, 0.0],
            [0.5, 2.0, 5.0]
        ], dtype=self.xp.float32)

        expected_output = self.xp.array([
            [0.0, 0.0, 0.0],
            [0.5, 2.0, 5.0]
        ], dtype=self.xp.float32)

        actual_output = self.layer.forward(inputs, training=False)

        self.assertIsNone(self.layer.output)
        self.xp.testing.assert_array_almost_equal(
            actual_output,
            expected_output,
            decimal=4,
            err_msg="Forward pass failed: did not clamp negative values correctly."
        )

    def test_backward_pass(self):
        """Verify that gradients only flow through positive input paths."""

        # Inputs to dictate the active/inactive mask
        inputs = self.xp.array([
            [-2.0, 0.0, 1.0, 3.0]
        ], dtype=self.xp.float32)

        # Upstream gradients received from the next layer
        dvalues = self.xp.array([
            [0.5, 0.5, 0.5, 0.5]
        ], dtype=self.xp.float32)

        # Expected: 0 gradient for inputs <= 0, and passed-through gradient for inputs > 0
        expected_dinputs = self.xp.array([
            [0.0, 0.0, 0.5, 0.5]
        ], dtype=self.xp.float32)

        self.layer.forward(inputs, training=True)
        self.layer.backward(dvalues)

        actual_dinputs = self.layer.dinputs

        self.xp.testing.assert_array_almost_equal(
            actual_dinputs,
            expected_dinputs,
            decimal=4,
            err_msg="Backward pass failed: gradient routing mismatch."
        )

    def test_inference_clears_forward_cache(self):
        """Inference forward releases any cached training activation and blocks backward()."""
        inputs = self.xp.array([[-1.0, 2.0, 0.0]], dtype=self.xp.float32)
        dvalues = self.xp.ones_like(inputs)

        self.layer.forward(inputs, training=True)
        self.assertIsNotNone(self.layer.output)

        self.layer.forward(inputs, training=False)
        self.assertIsNone(self.layer.output)
        with self.assertRaises(RuntimeError):
            self.layer.backward(dvalues)

    def test_forward_does_not_mutate_input(self):
        """Forward pass should not alter incoming inputs."""
        layer = self.make_built_layer(ReLU, input_shape=(4,))
        inputs = self.xp.array([
            [-2.0, 0.0, 1.0, 3.0]
        ], dtype=self.xp.float32)
        original_inputs = inputs.copy()

        layer.forward(inputs, training=False)
        self.xp.testing.assert_array_equal(inputs, original_inputs)

    def test_backward_does_not_mutate_dvalues(self):
        """Backward pass should not alter incoming dvalues."""
        layer = self.make_built_layer(ReLU, input_shape=(4,))

        inputs = self.xp.array([
            [-2.0, 0.0, 1.0, 3.0]
        ], dtype=self.xp.float32)

        layer.forward(inputs, training=True)

        dvalues = self.xp.array([
            [0.5, 1.5, -2.0, 3.0]
        ], dtype=self.xp.float32)
        original_dvalues = dvalues.copy()

        layer.backward(dvalues)

        self.xp.testing.assert_array_equal(dvalues, original_dvalues)

    def test_backward_mixed_dtypes_and_nan(self):
        """fp16 output with fp32 dvalues keeps dvalues' dtype; a NaN gradient at an
        inactive unit is zeroed on both CPU and GPU backends."""
        layer = self.make_built_layer(ReLU, input_shape=(5,))
        inputs = self.xp.array([[-2.0, 0.0, 2.0, 3.0, 1.0]], dtype=self.xp.float16)
        dvalues = self.xp.array([[5.0, float("nan"), 7.0, -1.0, float("nan")]],
                                dtype=self.xp.float32)
        expected = self.xp.array([[0.0, 0.0, 7.0, -1.0, float("nan")]],
                                 dtype=self.xp.float32)

        layer.forward(inputs, training=True)
        dinputs = layer.backward(dvalues)

        self.assertEqual(dinputs.dtype, self.xp.float32)
        self.xp.testing.assert_array_equal(dinputs, expected)


base_case.register_test_suites(globals(), TestReLU)
