# Array engine

[Documentation](../README.md)

Calc Flow's array engine works with immutable native arrays and with
explicitly registered NumPy and JAX providers. Native arrays share compatible
Arrow and NumPy buffers and support eager operations, reusable batch graphs
and ordered sequence processing.

- [Arrays and matrices guide](guide.md)
- [Operator reference](operators.md)
- [Python API](python-api.md)
- [Rust API](rust-api.md)
- [Array expression lowering](expressions.md)
- [Array expression workflows](workflows.md)
- [Native sequence recovery](sequence-recovery.md)

For Arrow table calculations, see the [table engine](../table-engine/README.md).
