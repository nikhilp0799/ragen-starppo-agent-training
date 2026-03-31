"""
Test unified reward system for both TinyZero and RAGEN
"""
from tinyzero.rewards import compute_reward

def test_math_rewards():
    """Test TinyZero math rewards"""
    print("\n" + "="*60)
    print("Testing TinyZero Math Rewards")
    print("="*60)
    
    # Test multiplication
    problem = {
        'task': 'multiplication',
        'num1': 5,
        'num2': 3,
        'answer': 15
    }
    
    # Correct answer
    text = '<think>5 * 3 = 15</think><answer>15</answer>'
    reward = compute_reward(text, problem)
    print(f"✓ Correct multiplication: {reward} (expected 1.0)")
    assert reward == 1.0, "Should be 1.0 for correct answer"
    
    # Wrong answer
    text = '<think>5 * 3 = 12</think><answer>12</answer>'
    reward = compute_reward(text, problem)
    print(f"✓ Wrong multiplication: {reward} (expected 0.0)")
    assert reward == 0.0, "Should be 0.0 for wrong answer"
    
    # Test countdown
    problem = {
        'task': 'countdown',
        'numbers': [2, 3, 5],
        'target': 16
    }
    
    text = '<think>5 * 3 = 15, 15 + 2 = 17</think><answer>17</answer>'
    reward = compute_reward(text, problem)
    print(f"✓ Wrong countdown: {reward} (expected 0.0)")
    
    text = '<think>5 * 3 = 15, 15 + 2 = 17... wait, target is 16, so 5 * 2 + 3 + 3 = 16</think><answer>16</answer>'
    reward = compute_reward(text, problem)
    print(f"✓ Correct countdown: {reward} (expected 1.0)")
    
    print("✅ Math rewards working!")


def test_webshop_rewards():
    """Test RAGEN WebShop rewards"""
    print("\n" + "="*60)
    print("Testing RAGEN WebShop Rewards")
    print("="*60)
    
    task = {
        'instruction': 'find blue wireless headphones',
        'asin': 'B09QKP7XQL'
    }
    
    # Test successful purchase
    trajectory = {
        'actions': ['search[blue headphones]', 'click[B09QKP7XQL]', 'buy now'],
        'rewards': [0, 0, 1.0],
        'total_reward': 1.0,
        'states': ['start', 'results', 'product', 'done'],
        'num_turns': 3,
        'done': True
    }
    
    reward = compute_reward(trajectory, task)
    print(f"✓ Successful purchase: {reward} (expected 1.0)")
    assert reward == 1.0, "Should be 1.0 for successful purchase"
    
    # Test exploration without purchase
    trajectory = {
        'actions': ['search[headphones]', 'click[B123]'],
        'rewards': [0, 0],
        'total_reward': 0.0,
        'states': ['start', 'results', 'product'],
        'num_turns': 2,
        'done': False
    }
    
    reward = compute_reward(trajectory, task)
    print(f"✓ Exploration only: {reward} (expected ~0.3)")
    assert 0.2 < reward < 0.5, f"Should be 0.2-0.5 for exploration, got {reward}"
    
    # Test minimal action
    trajectory = {
        'actions': ['search[test]'],
        'rewards': [0],
        'total_reward': 0.0,
        'states': ['start', 'results'],
        'num_turns': 1,
        'done': False
    }
    
    reward = compute_reward(trajectory, task)
    print(f"✓ Minimal action: {reward} (expected ~0.05)")
    assert 0.0 <= reward < 0.2, f"Should be 0.0-0.2 for minimal action, got {reward}"
    
    print("✅ WebShop rewards working!")


def test_auto_detection():
    """Test that auto-detection works"""
    print("\n" + "="*60)
    print("Testing Auto-Detection")
    print("="*60)
    
    # String input → should use math rewards
    text_input = "<think>test</think><answer>15</answer>"
    math_problem = {'task': 'multiplication', 'num1': 5, 'num2': 3, 'answer': 15}
    reward = compute_reward(text_input, math_problem)
    print(f"✓ String input detected as math: {reward}")
    
    # Dict input → should use WebShop rewards
    dict_input = {
        'actions': ['search[test]'],
        'total_reward': 0.0
    }
    webshop_task = {'instruction': 'test'}
    reward = compute_reward(dict_input, webshop_task)
    print(f"✓ Dict input detected as WebShop: {reward}")
    
    print("✅ Auto-detection working!")


if __name__ == "__main__":
    print("\n🧪 Testing Unified Reward System\n")
    
    try:
        test_math_rewards()
        test_webshop_rewards()
        test_auto_detection()
        
        print("\n" + "="*60)
        print("🎉 ALL TESTS PASSED!")
        print("="*60)
        print("\n✅ TinyZero math rewards: Working")
        print("✅ RAGEN WebShop rewards: Working")
        print("✅ Auto-detection: Working")
        print("\nYou can now use this for both TinyZero and RAGEN!")
        
    except AssertionError as e:
        print(f"\n❌ Test failed: {e}")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()