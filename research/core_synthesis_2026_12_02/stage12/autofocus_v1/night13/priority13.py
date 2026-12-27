"""Additional score-side workers for existing VUS jobs. No new predictions."""
import rankwork as rw


if __name__=='__main__':
    pin = '00fd26fc9c44d6a792e6fc7f67aa70d6e40675b06021d886b925f38fd9f1e486'
    # Same per-curve lock and receipt. Check LOCAL first after the fast250 pass.
    other = tuple(a for a in rw.REST if a!='LOCAL')
    for arms in [('LOCAL',),other]:
        rw.REST = arms
        rw.work(pin,'vus')
