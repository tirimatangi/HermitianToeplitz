
// Helper for stopping the compiler optimizing everything away during speed test.
void doNothing(void *, unsigned u)
{
    (void)u;
    return;
}