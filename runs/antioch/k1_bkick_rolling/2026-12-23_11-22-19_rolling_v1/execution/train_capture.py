"""Add requested checkpoint saves without changing PPO or its regular save interval."""
from pathlib import Path

def capture_checkpoints(runner):
    original_log = runner.logger.log
    def log_with_checkpoint(*args, **kwargs):
        result = original_log(*args, **kwargs)
        iteration = kwargs['it']
        if iteration in (999, 1999) and runner.logger.writer is not None:
            assert runner.current_learning_iteration == iteration
            runner.save(str(Path(runner.logger.log_dir) / f'model_{iteration}.pt'))
        return result
    runner.logger.log = log_with_checkpoint

if __name__ == '__main__':
    from rsl_rl.runners import OnPolicyRunner
    original_init = OnPolicyRunner.__init__
    def init_with_capture(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        capture_checkpoints(self)
    OnPolicyRunner.__init__ = init_with_capture
    from k1_mjlab.scripts.train import main
    main()
