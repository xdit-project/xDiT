# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 7. phase=replay

See [instance_a_7.md](instance_a_7.md)

### 7.6 Random-number states

1. The states are those of [instance_a_2_8.md](instance_a_2_8.md): 2.8.3.1: the CPU state and, outside CPU mode, the CUDA state of the explicit device
   captured by `device.configure_mode()`. `device.get_rng_states()` and `device.set_rng_states()` get and set them
   (instance_a_2_8.md: 2.8.3.5-2.8.3.6). In CPU mode, only the CPU state exists ([requirements_HL.md](requirements_HL.md): HL140).
2. [instance_a_7_2.md](instance_a_7_2.md): 7.2.4 saves the current states, sets the states of the read, and sets the saved states again in a `finally`
   clause, also after a failure ([requirements_RL.md](requirements_RL.md): RL100.4, instance_a_7_2.md: 7.2.4). In a replay of the inputs of A, the states of the read
   come from the inputs file of A.
3. An exception of the get or of the set ends the rank ([instance_a_7_3.md](instance_a_7_3.md): 7.3.5).
